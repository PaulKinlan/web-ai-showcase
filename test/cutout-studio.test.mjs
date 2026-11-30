// Unit, worker-lifecycle, and static/design-system contract tests for /showcases/cutout-studio/
// (3D Parallax & Depth-Sandwiched Cutout Studio: ORMBG + Depth Anything v2 Small).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCutoutAndDepth,
  BACKDROP_PRESETS,
  buildBokehMipLevels,
  composeDepthBokeh,
  computeCircleOfConfusion,
  computeEditorialTextLayout,
  computeParallaxOffsets,
  computeStageDimensions,
  DEPTH_MODEL_ID,
  DEPTH_WASM_SIZE_MB,
  DEPTH_WEBGPU_SIZE_MB,
  dilateAlphaEuclidean,
  flattenImageToOpaqueWhite,
  formatLayerTelemetryJson,
  getPresetById,
  HEADLINE_PALETTES,
  ORMBG_DTYPE,
  ORMBG_MODEL_ID,
  ORMBG_SIZE_MB,
  resampleSingleChannel,
  sampleDepthColormap,
  separableBoxBlurRgba,
  separableWeightedBlurRgba,
  STUDIO_PRESETS,
  validateImageDimensions,
  VIEW_MODES,
} from "../showcases/cutout-studio/studio-core.mjs";
import {
  captureExportSnapshot,
  DepthStageClient,
  exportCanvasPngWithSnapshot,
  isDisposedError,
  loadUploadedImage,
  OrmbgStageClient,
} from "../showcases/cutout-studio/studio.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners.get(type) || [])]) fn(payload);
    },
  };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", "thumbnail must have RIFF header");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP", "thumbnail must have WEBP signature");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8 ") {
    return {
      width: buf.readUInt16LE(26) & 0x3fff,
      height: buf.readUInt16LE(28) & 0x3fff,
    };
  }
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  if (chunk === "VP8X") {
    return {
      width: (buf[24] | (buf[25] << 8) | (buf[26] << 16)) + 1,
      height: (buf[27] | (buf[28] << 8) | (buf[29] << 16)) + 1,
    };
  }
  throw new Error(`Unsupported WebP chunk type: ${chunk}`);
}

test("curated studio presets strictly reference rights-verified media/assets/ in manifest & ledger", () => {
  assert.equal(STUDIO_PRESETS.length, 6);
  assert.equal(VIEW_MODES.length, 4);
  assert.equal(BACKDROP_PRESETS.length, 5);
  assert.ok(HEADLINE_PALETTES.length >= 4);

  const manifest = JSON.parse(readFileSync(join(ROOT, "media/manifest.json"), "utf8"));
  const manifestIds = new Set(manifest.assets.map((a) => a.id));
  const ledger = JSON.parse(readFileSync(join(ROOT, "image-provenance/ledger.json"), "utf8"));
  const ledgerPaths = new Set(ledger.entries.flatMap((e) => e.paths));
  const paletteIds = new Set(HEADLINE_PALETTES.map((p) => p.id));

  const seen = new Set();
  for (const preset of STUDIO_PRESETS) {
    assert.ok(!seen.has(preset.id), `duplicate preset id: ${preset.id}`);
    seen.add(preset.id);
    assert.ok(
      preset.path.startsWith("media/assets/"),
      `preset must live under media/assets/: ${preset.path}`,
    );
    assert.ok(existsSync(join(ROOT, preset.path)), `preset file must exist: ${preset.path}`);
    assert.ok(manifestIds.has(preset.id), `preset must exist in media/manifest.json: ${preset.id}`);
    assert.ok(
      ledgerPaths.has(preset.path),
      `preset must be tracked in image-provenance/ledger.json: ${preset.path}`,
    );
    assert.ok(
      paletteIds.has(preset.defaultPalette),
      `invalid default palette: ${preset.defaultPalette}`,
    );
    assert.equal(getPresetById(preset.id).id, preset.id);
  }
  assert.equal(getPresetById("missing-id").id, STUDIO_PRESETS[0].id);

  // Every headline palette maps strictly to public/styles.css semantic tokens
  for (const p of HEADLINE_PALETTES) {
    for (const field of ["fillToken", "accentToken", "frameToken", "kickerToken"]) {
      assert.match(
        p[field],
        /^--[a-z-]+$/,
        `palette ${p.id}.${field} must reference a CSS custom property`,
      );
    }
  }
});

test("0x0 dimension guard, dynamic aspect-ratio stage sizing, and transparent-PNG white-flattening", async () => {
  assert.throws(() => validateImageDimensions(0, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(120, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(0, 80), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(NaN, 100), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(-10, 50), /zero intrinsic dimensions/i);
  assert.deepEqual(validateImageDimensions(640.4, 480.6), { width: 640, height: 481 });

  // Dynamic natural aspect ratio across portrait, landscape, square, and small uploads
  const portrait = computeStageDimensions(1200, 1600, 960);
  assert.equal(portrait.width, 720);
  assert.equal(portrait.height, 960);
  assert.ok(
    portrait.height > portrait.width,
    "portrait aspect ratio must stay portrait (never forced 3:2)",
  );

  const square = computeStageDimensions(1280, 1280, 960);
  assert.equal(square.width, 960);
  assert.equal(square.height, 960);

  const small = computeStageDimensions(240, 180, 960);
  assert.deepEqual(small, { width: 240, height: 180, scale: 1 });

  // Pure pixel-level white-flattening
  const src = new Uint8ClampedArray([
    10,
    20,
    30,
    0, // fully transparent -> opaque white
    0,
    0,
    0,
    128, // 50% black -> mid grey
    40,
    80,
    200,
    255, // fully opaque -> preserved
  ]);
  const flat = flattenImageToOpaqueWhite(src, 3, 1);
  assert.deepEqual([...flat.subarray(0, 4)], [255, 255, 255, 255]);
  assert.equal(flat[4], 127);
  assert.equal(flat[7], 255);
  assert.deepEqual([...flat.subarray(8, 12)], [40, 80, 200, 255]);

  // DOM upload helper flattens transparent PNG onto opaque white before drawImage, and rejects 0x0
  const ops = [];
  const res = await loadUploadedImage(
    { name: "sticker.png" },
    {
      readDataUrl: async () => "data:image/png;base64,AAA",
      decodeImage: async (url) => ({ src: url, naturalWidth: 320, naturalHeight: 200 }),
      createCanvas: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          set fillStyle(v) {
            ops.push(["fillStyle", v]);
          },
          fillRect: (...args) => ops.push(["fillRect", ...args]),
          drawImage: (...args) => ops.push(["drawImage", args[1], args[2], args[3], args[4]]),
        }),
        toDataURL: () => "data:image/png;base64,FLATTENED",
      }),
    },
  );
  assert.equal(res.width, 320);
  assert.equal(res.height, 200);
  assert.equal(res.dataUrl, "data:image/png;base64,FLATTENED");
  assert.deepEqual(ops[0], ["fillStyle", "rgb(255 255 255)"]);
  assert.deepEqual(ops[1], ["fillRect", 0, 0, 320, 200]);
  assert.deepEqual(ops[2], ["drawImage", 0, 0, 320, 200]);

  await assert.rejects(
    loadUploadedImage(
      { name: "broken-0x0.png" },
      {
        readDataUrl: async () => "data:image/png;base64,BAD",
        decodeImage: async () => ({ naturalWidth: 0, naturalHeight: 0 }),
      },
    ),
    /zero intrinsic dimensions/i,
  );
});

test("separable O(W·H) depth-guided bokeh keeps focal plane sharp, blurs far pixels, and suppresses foreground halo bleed", () => {
  const w = 32;
  const h = 16;
  const src = new Uint8ClampedArray(w * h * 4);
  const depth = new Uint8Array(w * h);
  const alpha = new Uint8Array(w * h);

  // Left half (x < 16): near in-focus checkerboard (depth=220, alpha=255)
  // Right half (x >= 16): far checkerboard (depth=30, alpha=0)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const o = i * 4;
      const bright = ((x + y) & 1) === 0;
      if (x < 16) {
        depth[i] = 220;
        alpha[i] = 255;
        src[o] = bright ? 240 : 20;
        src[o + 1] = bright ? 40 : 10;
        src[o + 2] = 20;
        src[o + 3] = 255;
      } else {
        depth[i] = 30;
        alpha[i] = 0;
        src[o] = bright ? 220 : 20;
        src[o + 1] = bright ? 220 : 20;
        src[o + 2] = bright ? 240 : 40;
        src[o + 3] = 255;
      }
    }
  }

  assert.equal(computeCircleOfConfusion(220, 220, { focusBand: 24, falloff: 92 }), 0);
  assert.equal(computeCircleOfConfusion(30, 220, { focusBand: 24, falloff: 92 }), 1);

  // Radius 0 is exact identity
  const idBlur = separableBoxBlurRgba(src, w, h, 0);
  assert.deepEqual(idBlur, src);

  // Depth-guided bokeh with focusDepth=220 keeps left half crisp and blurs right half smoothly
  const mips = buildBokehMipLevels(src, w, h, 6, { alpha });
  const bokeh = composeDepthBokeh(src, depth, w, h, {
    focusDepth: 220,
    blurRadius: 6,
    alpha,
    mipLevels: mips.levels,
  });

  // In-focus foreground pixel (x=4, y=8) stays exact original contrast
  const fgIdx = (8 * w + 4) * 4;
  assert.equal(bokeh[fgIdx], src[fgIdx]);

  // Far background checkerboard (x=24, y=8) collapses toward mean ~120
  const bgIdx = (8 * w + 24) * 4;
  assert.ok(
    bokeh[bgIdx] > 80 && bokeh[bgIdx] < 165,
    `expected blurred far pixel near ~120, got ${bokeh[bgIdx]}`,
  );

  // Background-weighted blur suppresses red foreground bleed into adjacent blue/grey background
  const solidTestW = 24;
  const solidTestH = 8;
  const haloSrc = new Uint8ClampedArray(solidTestW * solidTestH * 4);
  const haloAlpha = new Uint8Array(solidTestW * solidTestH);
  for (let y = 0; y < solidTestH; y++) {
    for (let x = 0; x < solidTestW; x++) {
      const i = y * solidTestW + x;
      const o = i * 4;
      if (x < 12) {
        haloAlpha[i] = 255;
        haloSrc[o] = 250;
        haloSrc[o + 1] = 0;
        haloSrc[o + 2] = 0;
        haloSrc[o + 3] = 255;
      } else {
        haloAlpha[i] = 0;
        haloSrc[o] = 0;
        haloSrc[o + 1] = 0;
        haloSrc[o + 2] = 240;
        haloSrc[o + 3] = 255;
      }
    }
  }
  const naive = separableBoxBlurRgba(haloSrc, solidTestW, solidTestH, 4, { passes: 2 });
  const weighted = separableWeightedBlurRgba(haloSrc, haloAlpha, solidTestW, solidTestH, 4, {
    passes: 2,
  });
  const seamBgOffset = (4 * solidTestW + 12) * 4;
  assert.ok(
    weighted[seamBgOffset] < naive[seamBgOffset] - 40,
    `background-weighted blur must strongly suppress red FG halo (weighted R=${
      weighted[seamBgOffset]
    } vs naive R=${naive[seamBgOffset]})`,
  );
  assert.ok(weighted[seamBgOffset + 2] > 210, "background blue channel stays clean at boundary");
});

test("Felzenszwalb-Huttenlocher O(W·H) Euclidean dilation produces true circular sticker masks", () => {
  const w = 41;
  const h = 41;
  const cx = 20;
  const cy = 20;
  const alpha = new Uint8Array(w * h);
  alpha[cy * w + cx] = 255;

  const dilated = dilateAlphaEuclidean(alpha, w, h, 6);
  // Center and cardinal distance=6 must be solid 255
  assert.equal(dilated[cy * w + cx], 255);
  assert.equal(dilated[cy * w + (cx + 6)], 255);
  assert.equal(dilated[(cy + 6) * w + cx], 255);
  // Diagonal (dx=4, dy=4) has Euclidean distance 5.657 <= 6 -> 255
  assert.equal(dilated[(cy + 4) * w + (cx + 4)], 255);
  // Diagonal corner (dx=6, dy=6) has Euclidean distance 8.485 > 7.3 -> 0 (NOT a square box!)
  assert.equal(dilated[(cy + 6) * w + (cx + 6)], 0);

  // Empty matte stays all zero; radius=0 binarizes cleanly
  assert.equal(dilateAlphaEuclidean(new Uint8Array(w * h), w, h, 8).reduce((a, b) => a + b, 0), 0);
  const bin = dilateAlphaEuclidean(alpha, w, h, 0);
  assert.equal(bin[cy * w + cx], 255);
  assert.equal(bin[cy * w + (cx + 1)], 0);
});

test("computeParallaxOffsets shifts 3 optical planes proportionally, overscans background, and respects frozen state", () => {
  const live = computeParallaxOffsets({
    tiltX: 1,
    tiltY: -0.5,
    strength: 0.8,
    width: 960,
    height: 640,
    depthSeparation: 90,
    frozen: false,
  });
  assert.ok(live.bg.dx < 0, "background must shift opposite positive tiltX");
  assert.ok(
    live.mid.dx > 0 && live.mid.dx < live.fg.dx,
    "mid typography plane must sit strictly between bg and fg",
  );
  assert.ok(live.fg.dx > live.mid.dx, "foreground cutout must exhibit largest parallax shift");
  assert.ok(live.bg.scale > 1.02, "background must overscan to prevent exposed edges");
  assert.ok(live.depthBoost > 1, "strong depthSeparation must boost parallax subtly");

  const frozen = computeParallaxOffsets({
    tiltX: 1,
    tiltY: 1,
    strength: 1,
    width: 960,
    height: 640,
    frozen: true,
  });
  assert.equal(frozen.bg.dx, 0);
  assert.equal(frozen.mid.dx, 0);
  assert.equal(frozen.fg.dx, 0);
  assert.equal(frozen.bg.scale, 1);
  assert.equal(frozen.fg.scale, 1);
});

test("analyzeCutoutAndDepth, resampling, typography layout, and JSON telemetry exporter work across full & partial stages", () => {
  const w = 10;
  const h = 10;
  const alpha = new Uint8Array(w * h);
  const depth = new Uint8Array(w * h);

  // 4x4 foreground center (16 px) with alpha=250 & near depth=210
  // 1-pixel soft edge strip (8 px) with alpha=120 & depth=140
  // Remaining 76 px background with alpha=5 & far depth=50
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x >= 3 && x < 7 && y >= 3 && y < 7) {
        alpha[i] = 250;
        depth[i] = 210;
      } else if (x === 2 && y >= 1 && y < 9) {
        alpha[i] = 120;
        depth[i] = 140;
      } else {
        alpha[i] = 5;
        depth[i] = 50;
      }
    }
  }

  const diag = analyzeCutoutAndDepth({
    alpha,
    depth,
    width: w,
    height: h,
    rawDepthMeta: { rawMin: 0.4, rawMax: 9.8, rawMean: 4.1, rawDims: [10, 10] },
  });
  assert.equal(diag.hasMatte, true);
  assert.equal(diag.hasDepth, true);
  assert.equal(diag.solidFgPct, 16);
  assert.equal(diag.softEdgePct, 8);
  assert.equal(diag.solidBgPct, 76);
  assert.equal(diag.fgMeanDepth, 210);
  assert.equal(diag.bgMeanDepth, 50);
  assert.equal(diag.depthSeparation, 160);
  assert.equal(diag.autoFocusDepth, 210);
  assert.equal(diag.depthConsistency, "strong");
  assert.equal(diag.bbox.width, 4);
  assert.equal(diag.bbox.height, 4);

  // Partial stage: ORMBG only
  const matteOnly = analyzeCutoutAndDepth({ alpha, depth: null, width: w, height: h });
  assert.equal(matteOnly.hasMatte, true);
  assert.equal(matteOnly.hasDepth, false);
  assert.equal(matteOnly.depthSeparation, null);
  assert.equal(matteOnly.depthConsistency, "single-stage");

  // Partial stage: Depth only
  const depthOnly = analyzeCutoutAndDepth({ alpha: null, depth, width: w, height: h });
  assert.equal(depthOnly.hasMatte, false);
  assert.equal(depthOnly.hasDepth, true);
  assert.equal(depthOnly.solidFgPct, null);
  assert.equal(depthOnly.depthConsistency, "single-stage");

  // Resampling, colormap, editorial layout
  const resampled = resampleSingleChannel(depth, 10, 10, 20, 20);
  assert.equal(resampled.length, 400);
  const [r, g, b] = sampleDepthColormap(0.85, "turbo");
  assert.ok(r >= 0 && r <= 255 && g >= 0 && g <= 255 && b >= 0 && b <= 255);
  const layout = computeEditorialTextLayout("PORTRAIT", "ISSUE 06", 960, 640);
  assert.equal(layout.headline, "PORTRAIT");
  assert.ok(layout.fontSize >= 48 && layout.fontSize <= 220);

  // Snapshot-stamped JSON telemetry
  const json = formatLayerTelemetryJson({
    exportedAt: "2026-11-28T21:15:00.000Z",
    sourceId: "face-young-woman",
    sourceLabel: "Editorial Portrait",
    naturalWidth: 1280,
    naturalHeight: 850,
    stageWidth: 960,
    stageHeight: 638,
    ormbgDevice: "wasm",
    ormbgDtype: "q8",
    depthDevice: "webgpu",
    depthDtype: "fp16",
    stagesAvailable: { ormbg: true, depth: true },
    timingsMs: { ormbg: 4100, depth: 820 },
    controls: { viewMode: "poster", headline: "PORTRAIT", bokehRadius: 14, focusDepth: 210 },
    diagnostics: diag,
  });
  const parsed = JSON.parse(json);
  assert.equal(parsed.schema, "webai.cutout-studio.v1");
  assert.equal(parsed.models.stage1Matting.modelId, ORMBG_MODEL_ID);
  assert.equal(parsed.models.stage1Matting.sizeMB, ORMBG_SIZE_MB);
  assert.equal(parsed.models.stage2Depth.modelId, DEPTH_MODEL_ID);
  assert.equal(parsed.models.stage2Depth.sizeMB, DEPTH_WEBGPU_SIZE_MB);
  assert.equal(parsed.diagnostics.depthSeparation, 160);
});

test("snapshot-stamped PNG export remains immutable even if studio source mutates mid-encode", async () => {
  const mutableSource = {
    id: "face-young-woman",
    label: "Editorial Portrait",
    width: 960,
    height: 638,
  };
  const snapPreview = captureExportSnapshot({ ...mutableSource, mode: "poster", suffix: "poster" });
  assert.equal(snapPreview.filename, "cutout-studio-face-young-woman-poster.png");

  let resolveBlob;
  const delivered = [];
  const exportPromise = exportCanvasPngWithSnapshot(
    {},
    {
      id: mutableSource.id,
      label: mutableSource.label,
      mode: "poster",
      width: mutableSource.width,
      height: mutableSource.height,
      suffix: "poster",
    },
    {
      encodePng: () =>
        new Promise((res) => {
          resolveBlob = res;
        }),
      deliver: (blob, filename) => delivered.push({ blob, filename }),
    },
  );

  // Simulate user switching presets mid-encode!
  mutableSource.id = "obj-cat";
  mutableSource.width = 720;
  mutableSource.height = 960;

  resolveBlob(new Blob(["png-bytes"], { type: "image/png" }));
  const finalSnap = await exportPromise;
  assert.equal(finalSnap.id, "face-young-woman");
  assert.equal(finalSnap.width, 960);
  assert.equal(finalSnap.height, 638);
  assert.equal(delivered.length, 1);
  assert.equal(delivered[0].filename, "cutout-studio-face-young-woman-poster.png");
});

test("OrmbgStageClient and DepthStageClient enforce strict FIFO serialization, coalesced load, error teardown, and DISPOSED lifecycle", async () => {
  // 1. OrmbgStageClient
  const oWorkers = [];
  const ormbg = new OrmbgStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      oWorkers.push(w);
      return w;
    },
  });

  // Coalesced load()
  const ol1 = ormbg.load();
  const ol2 = ormbg.load();
  assert.equal(oWorkers.length, 1);
  assert.equal(oWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase unattributed error terminates & nulls worker so Retry spawns a clean worker
  oWorkers[0].emit("message", { data: { type: "error", message: "Offline ONNX fetch failed" } });
  await assert.rejects(ol1, /Offline ONNX/);
  await assert.rejects(ol2, /Offline ONNX/);
  assert.equal(oWorkers[0].terminated, true);
  assert.equal(ormbg.worker, null);

  // Retry spawns worker #2; stale events from worker #1 ignored
  const ol3 = ormbg.load();
  assert.equal(oWorkers.length, 2);
  oWorkers[0].emit("error", { message: "stale worker crash" });
  assert.equal(ormbg.worker, oWorkers[1]);
  oWorkers[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", inputSize: 1024 },
  });
  const oInfo = await ol3;
  assert.equal(oInfo.modelId, ORMBG_MODEL_ID);
  assert.equal(ormbg.ready, true);

  // Ready load() posts 0 extra load messages
  await ormbg.load();
  assert.equal(oWorkers[1].posted.filter((m) => m.type === "load").length, 1);

  // Strict FIFO serialization of concurrent segment() calls
  const os1 = ormbg.segment("https://example.test/a.jpg");
  const os2 = ormbg.segment("https://example.test/b.jpg");
  const segBefore = oWorkers[1].posted.filter((m) => m.type === "segment");
  assert.equal(segBefore.length, 1, "only ONE segment request may be in-flight");
  assert.equal(segBefore[0].image, "https://example.test/a.jpg");

  // Per-id error rejects #1 and drains #2 cleanly without killing the worker
  oWorkers[1].emit("message", {
    data: { type: "error", id: segBefore[0].id, message: "Bad image" },
  });
  await assert.rejects(os1, /Bad image/);
  const segAfter = oWorkers[1].posted.filter((m) => m.type === "segment");
  assert.equal(segAfter.length, 2);
  assert.equal(segAfter[1].image, "https://example.test/b.jpg");

  // Orphaned result closes leaked cutout ImageBitmap safely
  let orphanClosed = false;
  oWorkers[1].emit("message", {
    data: {
      type: "result",
      id: 99999,
      cutout: {
        close() {
          orphanClosed = true;
        },
      },
    },
  });
  assert.equal(orphanClosed, true);

  // Queue #3 while #2 is in-flight, then dispose() -> immediate terminate + DISPOSED error
  const os3 = ormbg.segment("https://example.test/c.jpg");
  const oSeqBefore = ormbg.disposeSeq;
  await ormbg.dispose();
  assert.equal(ormbg.disposeSeq, oSeqBefore + 1);
  assert.equal(oWorkers[1].terminated, true);
  assert.equal(ormbg.ready, false);
  await assert.rejects(os2, (err) => isDisposedError(err));
  await assert.rejects(os3, (err) => isDisposedError(err));

  // 2. DepthStageClient
  const dWorkers = [];
  const depth = new DepthStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      dWorkers.push(w);
      return w;
    },
  });

  const dl1 = depth.load();
  const dl2 = depth.load();
  assert.equal(dWorkers.length, 1);
  assert.equal(dWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // messageerror terminates and rejects
  dWorkers[0].emit("messageerror", {});
  await assert.rejects(dl1, /unreadable message/);
  await assert.rejects(dl2, /unreadable message/);
  assert.equal(dWorkers[0].terminated, true);
  assert.equal(depth.worker, null);

  // Retry succeeds; stale worker #1 error ignored
  const dl3 = depth.load();
  dWorkers[0].emit("messageerror", {});
  assert.equal(depth.worker, dWorkers[1]);
  dWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  const dInfo = await dl3;
  assert.equal(dInfo.modelId, DEPTH_MODEL_ID);
  assert.equal(dInfo.dtype, "q8");

  // Strict FIFO serialization
  const dr1 = depth.estimate("https://example.test/1.jpg");
  const dr2 = depth.estimate("https://example.test/2.jpg");
  const dRunsBefore = dWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(dRunsBefore.length, 1);
  assert.equal(dRunsBefore[0].image, "https://example.test/1.jpg");

  // ArrayBuffer rehydration into Uint8Array
  const buf = new Uint8Array([10, 80, 180, 240]).buffer;
  dWorkers[1].emit("message", {
    data: {
      type: "result",
      id: dRunsBefore[0].id,
      width: 2,
      height: 2,
      depth: buf,
      ms: 120,
      device: "wasm",
      dtype: "q8",
    },
  });
  const dRes1 = await dr1;
  assert.ok(dRes1.depth instanceof Uint8Array);
  assert.deepEqual([...dRes1.depth], [10, 80, 180, 240]);

  const dRunsAfter = dWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(dRunsAfter.length, 2);
  assert.equal(dRunsAfter[1].image, "https://example.test/2.jpg");

  // Dispose mid-flight terminates immediately and rejects with DISPOSED error
  const dSeqBefore = depth.disposeSeq;
  await depth.dispose();
  assert.equal(depth.disposeSeq, dSeqBefore + 1);
  assert.equal(dWorkers[1].terminated, true);
  await assert.rejects(dr2, (err) => isDisposedError(err));
});

test("showcases/cutout-studio/ enforces design tokens, exact data-lines, reused workers, a11y, honest sizes, image-credit, and 3:2 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/cutout-studio");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing model workers rather than duplicating worker.js",
  );

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "studio.js"), "utf8");
  const core = readFileSync(join(dir, "studio-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/cutout-studio\/"/);
  assert.match(html, /<main[\s>]/, "index.html must include <main> landmark");
  assert.match(html, /class="skip-link/, "index.html must include a skip link");
  assert.match(html, /min-block-size:\s*44px/, "index.html must enforce >=44px tap targets");
  assert.match(html, /lib\/show-code\.js/, "index.html must wire lib/show-code.js");

  // public/image-credit.js must be included exactly once
  const creditMatches = html.match(/public\/image-credit\.js/g) || [];
  assert.equal(
    creditMatches.length,
    1,
    "index.html must include public/image-credit.js exactly once",
  );

  // Honest dual-backend disclosure for ORMBG (44.3 MB WASM q8) and Depth Anything v2 (~27 MB WASM q8 / ~50 MB WebGPU fp16)
  assert.match(html, /44\.3 MB WASM q8/);
  assert.match(html, /~27 MB WASM q8/);
  assert.match(html, /~50 MB WebGPU fp16/);

  // Zero raw hex anywhere in <style> AND never hardcode fixed 3:2 aspect-ratio on uploadable canvas
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    const css = m[1].replace(/\/\*[\s\S]*?\*\//g, "");
    assert.doesNotMatch(
      css,
      /#[0-9a-fA-F]{3,8}\b/,
      "showcases/cutout-studio/index.html <style> must use design-system tokens only (zero raw hex)",
    );
    assert.doesNotMatch(
      css,
      /aspect-ratio:\s*3\s*\/\s*2/,
      "must never hardcode fixed 3:2 aspect-ratio on uploadable canvases",
    );
    assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
    assert.doesNotMatch(css, /999px/);
    assert.doesNotMatch(css, /\bdashed\b/i);
  }

  // Fresh-visit primary CTAs start enabled, wire triggerPrimaryAction + tuckIndividual pack bar, and avoid hidden file input
  assert.doesNotMatch(html, /id="runBothBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="runOrmbgBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /id="runDepthBtn"[^>]*\bdisabled\b/);
  assert.doesNotMatch(html, /<input[^>]*type="file"[^>]*\bhidden\b/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.match(html, /modern-web-guidance consulted/);
  assert.match(js, /createModelPack/);
  assert.match(js, /tuckIndividual:\s*true/);
  assert.match(js, /triggerPrimaryAction/);

  // Zero innerHTML assignments, reused workers, exact cache-key modelIds, busy file lock, Promise.allSettled, pagehide
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "studio.js must never assign innerHTML");
  assert.match(js, /createModelLoader\(/);
  assert.match(js, /\.\.\/\.\.\/models\/ormbg-background-removal\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/depth-anything\/worker\.js/);
  assert.match(core, /ORMBG_MODEL_ID\s*=\s*"onnx-community\/ormbg-ONNX"/);
  assert.match(core, /DEPTH_MODEL_ID\s*=\s*"onnx-community\/depth-anything-v2-small"/);
  assert.equal(ORMBG_DTYPE, "q8");
  assert.equal(ORMBG_SIZE_MB, 44.3);
  assert.equal(DEPTH_WASM_SIZE_MB, 27);
  assert.equal(DEPTH_WEBGPU_SIZE_MB, 50);
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /fileInput\.disabled\s*=/);
  assert.match(js, /onDispose:/);
  assert.match(js, /pagehide/);

  // Pin hygiene: never directly pin @huggingface/transformers or onnxruntime-web inside studio files
  assert.doesNotMatch(js, /@huggingface\/transformers|onnxruntime-web/);
  assert.doesNotMatch(core, /@huggingface\/transformers|onnxruntime-web/);

  // Verify exact complete-function/class data-lines boundaries on every show-code disclosure
  const fileLineMap = {
    "./studio-core.mjs": core.split("\n"),
    "./studio.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.ok(
    showCodeMatches.length >= 3,
    "index.html must include >=3 Show the code disclosures with data-lines",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio (1080x720)
  const thumbPath = join(ROOT, "showcases/thumbs/cutout-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/cutout-studio.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 300_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
