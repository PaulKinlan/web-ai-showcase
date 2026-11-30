// Unit, worker-lifecycle, camera-abort, and static/design-system contract tests for
// /showcases/photo-darkroom/ (Photo Darkroom & Restoration Lab: IAT + MicroDehaze + UVDoc + Real-ESRGAN).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  ALL_STAGES_SIZE_MB,
  blendRgbaBuffers,
  buildDegradedSourceRgba,
  captureExportSnapshot,
  compositeCachedRecipe,
  computeLaplacianSharpness,
  computeLoupeViewport,
  computeLumaAndContrast,
  computeOpticalDelta,
  computeRgbLuminanceHistogram,
  computeWorkingDimensions,
  createDefaultRecipe,
  DARKROOM_PRESETS,
  DEHAZE_MODEL_ID,
  ESRGAN_MODEL_ID,
  EXPORT_FORMATS,
  FAST_PACK_SIZE_MB,
  flattenRgbaToOpaqueWhite,
  formatByteSize,
  formatDarkroomRecipeJson,
  getPresetById,
  IAT_MODEL_ID,
  INSPECT_LAYERS,
  planRecipeExecution,
  projectClientToImage,
  resampleRgbaBilinear,
  RESTORATION_STAGES,
  simulateHazeRgba,
  simulateLowLightRgba,
  simulatePageCurlRgba,
  STAGE_IDS,
  UVDOC_MODEL_ID,
  validateImageDimensions,
} from "../showcases/photo-darkroom/darkroom-core.mjs";
import {
  CameraCaptureController,
  driveLoaderElement,
  encodeCanvasBlob,
  exportCanvasWithSnapshot,
  FifoStageClient,
  isDisposedError,
  loadUploadedImage,
  STAGE_WORKER_URLS,
} from "../showcases/photo-darkroom/darkroom.js";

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
    postMessage(msg, transfer) {
      posted.push({ msg, transfer: transfer || [] });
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

test("curated darkroom presets reference rights-verified media/assets/ in manifest & provenance ledger", () => {
  assert.equal(DARKROOM_PRESETS.length, 4);
  assert.equal(RESTORATION_STAGES.length, 4);
  assert.equal(INSPECT_LAYERS.length, 4);
  assert.equal(EXPORT_FORMATS.length, 3);
  assert.equal(FAST_PACK_SIZE_MB, 5);
  assert.equal(ALL_STAGES_SIZE_MB, 102);

  const manifest = JSON.parse(readFileSync(join(ROOT, "media/manifest.json"), "utf8"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  const ledger = JSON.parse(readFileSync(join(ROOT, "image-provenance/ledger.json"), "utf8"));
  const ledgerPaths = new Set(ledger.entries.flatMap((e) => e.paths));

  const seen = new Set();
  for (const preset of DARKROOM_PRESETS) {
    assert.ok(!seen.has(preset.id), `duplicate preset id: ${preset.id}`);
    seen.add(preset.id);
    assert.ok(
      preset.path.startsWith("media/assets/"),
      `preset must live under media/assets/: ${preset.path}`,
    );
    assert.ok(existsSync(join(ROOT, preset.path)), `preset file must exist: ${preset.path}`);
    assert.ok(manifestById.has(preset.id), `preset missing from media/manifest.json: ${preset.id}`);
    assert.ok(
      ledgerPaths.has(preset.path),
      `preset missing from image-provenance/ledger.json: ${preset.path}`,
    );
    const mEntry = manifestById.get(preset.id);
    assert.equal(
      preset.attribution,
      mEntry.attribution,
      `attribution must match manifest for ${preset.id}`,
    );
    assert.equal(getPresetById(preset.id).id, preset.id);
  }
  assert.equal(getPresetById("nonexistent").id, DARKROOM_PRESETS[0].id);

  // Reused model workers exist on disk
  for (const id of STAGE_IDS) {
    assert.ok(existsSync(STAGE_WORKER_URLS[id]), `reused worker missing on disk: ${id}`);
  }
});

test("0x0 dimension guard, aspect-ratio working dimensions, white-flattening, and 1:1 coordinate projection", async () => {
  assert.throws(() => validateImageDimensions(0, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(200, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(0, 150), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(-4, 100), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(NaN, 100), /zero intrinsic dimensions/i);

  const portrait = computeWorkingDimensions(1200, 1600, 768);
  assert.equal(portrait.width, 576);
  assert.equal(portrait.height, 768);
  assert.ok(portrait.height > portrait.width);

  const tiny = computeWorkingDimensions(180, 120, 768);
  assert.deepEqual(tiny, { width: 180, height: 120, scale: 1 });

  // Pure alpha white-flattening
  const rgba = new Uint8ClampedArray([
    10,
    20,
    30,
    0, // transparent -> pure white
    0,
    0,
    0,
    128, // 50% black -> mid grey
    40,
    90,
    210,
    255, // opaque -> preserved
  ]);
  const flat = flattenRgbaToOpaqueWhite(rgba, 3, 1);
  assert.deepEqual([...flat.subarray(0, 4)], [255, 255, 255, 255]);
  assert.equal(flat[4], 127);
  assert.equal(flat[7], 255);
  assert.deepEqual([...flat.subarray(8, 12)], [40, 90, 210, 255]);

  // DOM upload helper flattens transparent PNG onto opaque white before drawImage, and rejects 0x0
  const ops = [];
  const loaded = await loadUploadedImage(
    { name: "transparent-logo.png" },
    {
      readDataUrl: async () => "data:image/png;base64,AAA",
      decodeImage: async () => ({ naturalWidth: 400, naturalHeight: 200 }),
      createCanvas: () => ({
        width: 0,
        height: 0,
        getContext: () => ({
          set fillStyle(v) {
            ops.push(["fillStyle", v]);
          },
          fillRect: (...args) => ops.push(["fillRect", ...args]),
          drawImage: (...args) => ops.push(["drawImage", args[1], args[2], args[3], args[4]]),
          getImageData: () => ({ data: new Uint8ClampedArray(400 * 200 * 4).fill(255) }),
        }),
      }),
    },
  );
  assert.equal(loaded.width, 400);
  assert.equal(loaded.height, 200);
  assert.deepEqual(ops[0], ["fillStyle", "rgb(255 255 255)"]);
  assert.deepEqual(ops[1], ["fillRect", 0, 0, 400, 200]);
  assert.deepEqual(ops[2], ["drawImage", 0, 0, 400, 200]);

  await assert.rejects(
    loadUploadedImage(
      { name: "broken.png" },
      {
        readDataUrl: async () => "data:image/png;base64,BAD",
        decodeImage: async () => ({ naturalWidth: 0, naturalHeight: 0 }),
      },
    ),
    /zero intrinsic dimensions/i,
  );

  // Exact 1:1 coordinate projection (clamped cleanly)
  const pt = projectClientToImage(
    250,
    175,
    { left: 50, top: 75, width: 400, height: 200 },
    800,
    400,
  );
  assert.equal(pt.nx, 0.5);
  assert.equal(pt.ny, 0.5);
  assert.equal(pt.x, 400);
  assert.equal(pt.y, 200);

  const clamped = projectClientToImage(
    999,
    -20,
    { left: 50, top: 75, width: 400, height: 200 },
    800,
    400,
  );
  assert.equal(clamped.nx, 1);
  assert.equal(clamped.ny, 0);
});

test("RGB + Rec.709 luminance histogram, Laplacian sharpness delta, and optical simulators behave accurately", () => {
  const w = 24;
  const h = 24;
  // Crisp high-frequency checkerboard
  const sharpBuf = new Uint8ClampedArray(w * h * 4);
  // Flat mid-grey image (zero edges)
  const flatBuf = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const hi = ((x + y) & 1) === 0;
      sharpBuf[o] = hi ? 240 : 20;
      sharpBuf[o + 1] = hi ? 220 : 30;
      sharpBuf[o + 2] = hi ? 200 : 40;
      sharpBuf[o + 3] = 255;

      flatBuf[o] = 128;
      flatBuf[o + 1] = 128;
      flatBuf[o + 2] = 128;
      flatBuf[o + 3] = 255;
    }
  }

  const sharpScore = computeLaplacianSharpness(sharpBuf, w, h);
  const flatScore = computeLaplacianSharpness(flatBuf, w, h);
  assert.equal(flatScore, 0, "flat image must have 0 Laplacian variance");
  assert.ok(
    sharpScore > 10000,
    `checkerboard must have high Laplacian variance, got ${sharpScore}`,
  );
  assert.equal(
    computeLaplacianSharpness(new Uint8ClampedArray(16), 2, 2),
    0,
    "<3x3 returns 0 safely",
  );

  const hist = computeRgbLuminanceHistogram(sharpBuf, w, h, 32);
  assert.equal(hist.bins, 32);
  assert.equal(hist.pixelCount, w * h);
  const rSum = hist.r.reduce((a, b) => a + b, 0);
  const lSum = hist.luma.reduce((a, b) => a + b, 0);
  assert.equal(rSum, w * h);
  assert.equal(lSum, w * h);

  // Low-light simulator reduces mean luminance deterministically
  const dark = simulateLowLightRgba(sharpBuf, w, h, 0.7);
  const origLuma = computeLumaAndContrast(sharpBuf, w, h);
  const darkLuma = computeLumaAndContrast(dark, w, h);
  assert.ok(
    darkLuma.meanLuma < origLuma.meanLuma * 0.45,
    "low-light simulator must darken substantially",
  );

  // Haze simulator flattens RMS contrast and raises dark shadows toward airlight
  const hazy = simulateHazeRgba(sharpBuf, w, h, 0.7);
  const hazyLuma = computeLumaAndContrast(hazy, w, h);
  assert.ok(
    hazyLuma.rmsContrast < origLuma.rmsContrast * 0.5,
    "haze simulator must flatten RMS contrast",
  );

  // Page-curl simulator warps geometry cleanly
  const curled = simulatePageCurlRgba(sharpBuf, w, h, 0.6);
  assert.equal(curled.length, sharpBuf.length);
  assert.notDeepEqual(curled, sharpBuf);

  // Composed degraded preview + optical delta
  const degraded = buildDegradedSourceRgba(sharpBuf, w, h, {
    lowLight: true,
    haze: true,
    curl: false,
  });
  const delta = computeOpticalDelta(degraded, w, h, sharpBuf, w, h, 32);
  assert.ok(
    delta.sharpnessDeltaPct > 50,
    `clean vs degraded must show positive sharpness gain, got ${delta.sharpnessDeltaPct}`,
  );
  assert.ok(delta.after.histogram.bins === 32);
});

test("wet/dry pixel blend, bilinear resampler, non-destructive recipe planner, and 4x loupe viewport", () => {
  const dry = new Uint8ClampedArray([0, 0, 0, 255, 100, 100, 100, 255]);
  const wet = new Uint8ClampedArray([200, 100, 50, 255, 200, 200, 200, 255]);

  const b0 = blendRgbaBuffers(dry, 2, 1, wet, 2, 1, 0);
  assert.deepEqual([...b0.rgba], [...dry]);

  const b100 = blendRgbaBuffers(dry, 2, 1, wet, 2, 1, 100);
  assert.deepEqual([...b100.rgba], [...wet]);

  const b50 = blendRgbaBuffers(dry, 2, 1, wet, 2, 1, 50);
  assert.deepEqual([...b50.rgba], [100, 50, 25, 255, 150, 150, 150, 255]);

  // Cross-resolution blend (e.g. 4x ESRGAN upsampled wet output blended with smaller dry input)
  const upWet = resampleRgbaBilinear(wet, 2, 1, 4, 2);
  const mixed = blendRgbaBuffers(dry, 2, 1, upWet, 4, 2, 50);
  assert.equal(mixed.width, 4);
  assert.equal(mixed.height, 2);
  assert.equal(mixed.rgba.length, 4 * 2 * 4);

  // Incremental recipe dependency planner: changing downstream Stage 2 blend MUST NOT invalidate Stage 1!
  const recipe = createDefaultRecipe();
  recipe.iat = { enabled: true, blend: 100 };
  recipe.dehaze = { enabled: true, blend: 60 };
  recipe.uvdoc = { enabled: false, blend: 100 };
  recipe.esrgan = { enabled: false, blend: 100 };

  const stageCache = {
    iat: { inputSig: "img#1", wetRgba: wet, wetWidth: 2, wetHeight: 1, ms: 120 },
    dehaze: { inputSig: "img#1|iat@100", wetRgba: wet, wetWidth: 2, wetHeight: 1, ms: 240 },
  };
  const readyStages = { iat: true, dehaze: true, uvdoc: false, esrgan: false };

  const planHit = planRecipeExecution({ recipe, readyStages, stageCache, inputKey: "img#1" });
  assert.deepEqual(
    planHit.stagesToRun,
    [],
    "scrubbing terminal Stage 2 blend requires 0 worker re-runs",
  );
  assert.deepEqual(planHit.stagesReused, ["iat", "dehaze"]);
  assert.equal(planHit.canCompositeNow, true);

  // Scrubbing upstream Stage 1 blend invalidates ONLY downstream Stage 2, keeping Stage 1 cached!
  const recipeUpChanged = { ...recipe, iat: { enabled: true, blend: 50 } };
  const planDownOnly = planRecipeExecution({
    recipe: recipeUpChanged,
    readyStages,
    stageCache,
    inputKey: "img#1",
  });
  assert.deepEqual(
    planDownOnly.stagesReused,
    ["iat"],
    "Stage 1 stays cached when its own blend changes",
  );
  assert.deepEqual(planDownOnly.stagesToRun, ["dehaze"], "only downstream Stage 2 needs re-run");

  // 0 ms local re-composite over cached outputs
  const comp = compositeCachedRecipe({
    sourceRgba: dry,
    sourceWidth: 2,
    sourceHeight: 1,
    recipe,
    stageCache,
    inputKey: "img#1",
  });
  assert.equal(comp.appliedStages.length, 2);
  assert.equal(comp.staleStages.length, 0);

  // Loupe viewport stays bounded inside image even at extreme corners
  const loupe = computeLoupeViewport({
    nx: 0.99,
    ny: 0.95,
    imgWidth: 640,
    imgHeight: 400,
    loupeDiameter: 156,
    zoom: 4,
  });
  assert.ok(loupe.sx >= 0 && loupe.sx + loupe.sw <= 640);
  assert.ok(loupe.sy >= 0 && loupe.sy + loupe.sh <= 400);
  assert.equal(loupe.placeHudTop, true, "near bottom edge loupe HUD flips above lens");
});

test("FifoStageClient enforces coalesced load, loading-only progress, strict FIFO <=1 op, worker-identity guards, error teardown, orphan bitmap close, and decoupled disposeSeq", async () => {
  const workers = [];
  const client = new FifoStageClient({
    stageId: "iat",
    workerUrl: STAGE_WORKER_URLS.iat,
    label: "IAT Stage 1",
    modelId: IAT_MODEL_ID,
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });

  // 1. Coalesced load()
  const progressEvents = [];
  const l1 = client.load((p) => progressEvents.push(p));
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((x) => x.msg.type === "load").length, 1);

  // Progress forwarded while loading
  workers[0].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 42 } },
  });
  assert.equal(progressEvents.length, 1);

  // 2. Load-phase unattributed error terminates & nulls worker so Retry spawns a clean worker
  workers[0].emit("message", { data: { type: "error", message: "Offline ONNX 503" } });
  await assert.rejects(l1, /Offline ONNX 503/);
  await assert.rejects(l2, /Offline ONNX 503/);
  assert.equal(workers[0].terminated, true);
  assert.equal(client.worker, null);

  // 3. Retry spawns worker #2; stale events from worker #1 are completely ignored (and leaked bitmaps closed)
  const l3 = client.load((p) => progressEvents.push(p));
  assert.equal(workers.length, 2);
  workers[0].emit("error", { message: "stale worker crash" });
  workers[0].emit("messageerror", {});
  let staleWorkerBmpClosed = false;
  workers[0].emit("message", {
    data: {
      type: "result",
      id: 1,
      enhancedBmp: {
        close: () => {
          staleWorkerBmpClosed = true;
        },
      },
    },
  });
  assert.equal(staleWorkerBmpClosed, true, "stale worker message must close leaked ImageBitmaps");
  assert.equal(client.worker, workers[1]);

  workers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const info = await l3;
  assert.equal(info.modelId, IAT_MODEL_ID);
  assert.equal(client.ready, true);

  // Loading-only progress guard: stray progress after ready is ignored!
  const beforeStray = progressEvents.length;
  workers[1].emit("message", {
    data: { type: "progress", p: { status: "progress", progress: 99 } },
  });
  assert.equal(progressEvents.length, beforeStray, "progress must only forward while loading");

  // Subsequent load() when ready posts 0 extra load messages
  await client.load();
  assert.equal(workers[1].posted.filter((x) => x.msg.type === "load").length, 1);

  // 4. Strict FIFO <=1 in-flight op
  let bmp1Closed = 0;
  let bmp2Closed = 0;
  let bmp3Closed = 0;
  const bmp1 = {
    width: 64,
    height: 64,
    close: () => {
      bmp1Closed++;
    },
  };
  const bmp2 = {
    width: 64,
    height: 64,
    close: () => {
      bmp2Closed++;
    },
  };
  const bmp3 = {
    width: 64,
    height: 64,
    close: () => {
      bmp3Closed++;
    },
  };

  const r1 = client.run(bmp1, { maxSide: 512 });
  const r2 = client.run(bmp2, { maxSide: 512 });
  const runs1 = workers[1].posted.filter((x) => x.msg.type === "run");
  assert.equal(runs1.length, 1, "strictly <=1 op in flight");
  assert.equal(runs1[0].msg.bitmap, bmp1);
  assert.deepEqual(runs1[0].transfer, [bmp1]);

  // Per-id error rejects ONLY op #1 and drains op #2 cleanly without killing the worker
  workers[1].emit("message", {
    data: { type: "error", id: runs1[0].msg.id, message: "Bad tensor shape" },
  });
  await assert.rejects(r1, /Bad tensor shape/);
  assert.equal(client.ready, true, "per-id error must not kill a healthy worker");
  const runs2 = workers[1].posted.filter((x) => x.msg.type === "run");
  assert.equal(runs2.length, 2);
  assert.equal(runs2[1].msg.bitmap, bmp2);

  // 5. Orphaned result safely closes returned ImageBitmaps
  let orphanEnhancedClosed = false;
  let orphanGainClosed = false;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: 999999,
      enhancedBmp: {
        close: () => {
          orphanEnhancedClosed = true;
        },
      },
      gainBmp: {
        close: () => {
          orphanGainClosed = true;
        },
      },
    },
  });
  assert.equal(orphanEnhancedClosed, true);
  assert.equal(orphanGainClosed, true);

  // 6. Queue #3 while #2 is in flight, then dispose() -> increments disposeSeq, terminates immediately,
  // closes queued bitmap #3, and rejects #2 & #3 with tagged DISPOSED error!
  const r3 = client.run(bmp3, { maxSide: 512 });
  const seqBefore = client.disposeSeq;
  await client.dispose("User released IAT");
  assert.equal(client.disposeSeq, seqBefore + 1);
  assert.equal(workers[1].terminated, true);
  assert.equal(client.worker, null);
  assert.equal(client.ready, false);
  assert.equal(bmp3Closed, 1, "queued bitmap must be closed on dispose");
  await assert.rejects(r2, (err) => isDisposedError(err));
  await assert.rejects(r3, (err) => isDisposedError(err));

  // Running when unloaded closes bitmap immediately and rejects
  let unloadedBmpClosed = 0;
  await assert.rejects(
    client.run({
      close: () => {
        unloadedBmpClosed++;
      },
    }),
    /not initialised/i,
  );
  assert.equal(unloadedBmpClosed, 1);

  // 7. Fatal messageerror during load terminates worker and rejects cleanly
  const l4 = client.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /unreadable message/i);
  assert.equal(workers[2].terminated, true);
  assert.equal(client.worker, null);
});

test("CameraCaptureController enforces user-initiated start, _startGen late-stream abort guard, error classification, and track cleanup", async () => {
  let resolveGUM;
  let stoppedCount = 0;
  const fakeStream = {
    getTracks: () => [
      {
        stop: () => {
          stoppedCount++;
        },
      },
      {
        stop: () => {
          stoppedCount++;
        },
      },
    ],
  };

  // Late getUserMedia resolution after abort() MUST stop every track immediately
  const cam = new CameraCaptureController({
    getUserMedia: () =>
      new Promise((res) => {
        resolveGUM = res;
      }),
  });
  const startP = cam.start({ facingMode: "environment" });
  cam.abort();
  resolveGUM(fakeStream);
  const res = await startP;
  assert.equal(res, null, "aborted start() must resolve null");
  assert.equal(stoppedCount, 2, "all late tracks must be stopped by _startGen guard");
  assert.equal(cam.stream, null);
  assert.equal(cam.active, false);

  // Normal start -> stop cleans up all tracks
  let stoppedLive = 0;
  const liveStream = {
    getTracks: () => [{
      stop: () => {
        stoppedLive++;
      },
    }],
  };
  const cam2 = new CameraCaptureController({
    getUserMedia: async () => liveStream,
  });
  const got = await cam2.start({ facingMode: "user" });
  assert.equal(got, liveStream);
  assert.equal(cam2.active, true);
  cam2.stop();
  assert.equal(stoppedLive, 1);
  assert.equal(cam2.active, false);

  // OverconstrainedError fallback MUST check _startGen before invoking a second getUserMedia
  let gumCalls = 0;
  let rejectFirst;
  const cam3 = new CameraCaptureController({
    getUserMedia: () => {
      gumCalls += 1;
      if (gumCalls === 1) {
        return new Promise((_, rej) => {
          rejectFirst = rej;
        });
      }
      return Promise.resolve({ getTracks: () => [] });
    },
  });
  const startOver = cam3.start({ facingMode: "environment" });
  cam3.abort();
  const overErr = new Error("overconstrained");
  overErr.name = "OverconstrainedError";
  rejectFirst(overErr);
  const overRes = await startOver;
  assert.equal(
    overRes,
    null,
    "aborted start() must not invoke fallback getUserMedia after OverconstrainedError",
  );
  assert.equal(
    gumCalls,
    1,
    "fallback getUserMedia must not be called when aborted mid-first-request",
  );

  // Error classification covers denied, unavailable, busy, unsupported
  assert.equal(CameraCaptureController.classifyError({ name: "NotAllowedError" }).state, "denied");
  assert.equal(
    CameraCaptureController.classifyError({ name: "NotFoundError" }).state,
    "unavailable",
  );
  assert.equal(CameraCaptureController.classifyError({ name: "NotReadableError" }).state, "busy");
  assert.equal(CameraCaptureController.classifyError({ code: "UNSUPPORTED" }).state, "unsupported");
});

test("driveLoaderElement handles error -> Retry -> ready, checking -> error, check-timeout, and mid-wait released without hanging", async () => {
  function createMockLoaderRoot(initialState, handlers = {}) {
    const observers = new Set();
    const clicks = [];
    const root = {
      dataset: { state: initialState },
      setState(next) {
        root.dataset.state = next;
        for (const fn of [...observers]) fn();
      },
      querySelector(sel) {
        const cur = root.dataset.state;
        const primary = handlers[cur]?.primary;
        const fallback = handlers[cur]?.any;
        if (sel.includes(":not(.secondary)")) {
          return primary
            ? {
              click: () => {
                clicks.push(`${cur}:primary`);
                primary(root);
              },
            }
            : null;
        }
        const fn = primary || fallback;
        return fn
          ? {
            click: () => {
              clicks.push(`${cur}:any`);
              fn(root);
            },
          }
          : null;
      },
      clicks,
      get observerCount() {
        return observers.size;
      },
    };
    class FakeObserver {
      constructor(cb) {
        this._cb = cb;
      }
      observe() {
        observers.add(this._cb);
      }
      disconnect() {
        observers.delete(this._cb);
      }
    }
    return { root, FakeObserver };
  }

  // 1. Entry on "error" -> Retry -> checking -> download-required -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("error", {
      error: {
        any: (r) => {
          r.setState("checking");
          queueMicrotask(() => r.setState("download-required"));
        },
      },
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
    assert.equal(outcome, "ready");
    assert.deepEqual(root.clicks, ["error:any", "download-required:primary"]);
    assert.equal(root.observerCount, 0);
  }

  // 2. Entry on "error" with async Retry click (does not flip data-state synchronously!) -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("error", {
      error: {
        any: (r) => {
          queueMicrotask(() => {
            r.setState("downloading");
            queueMicrotask(() => r.setState("ready"));
          });
        },
      },
    });
    const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
    assert.equal(outcome, "ready");
    assert.deepEqual(root.clicks, ["error:any"]);
    assert.equal(root.observerCount, 0);
  }

  // 3. checking -> error -> Retry -> ready (Retry clicked BEFORE resolving error!)
  {
    const { root, FakeObserver } = createMockLoaderRoot("checking", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const p = driveLoaderElement(root, { ObserverImpl: FakeObserver });
    root.setState("error");
    assert.equal(await p, "ready");
    assert.deepEqual(root.clicks, ["error:any"]);
    assert.equal(root.observerCount, 0);
  }

  // 4. checking -> error -> Retry -> error (second error resolves cleanly, never loops!)
  {
    const { root, FakeObserver } = createMockLoaderRoot("checking", {
      error: {
        any: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("error"));
        },
      },
    });
    const p = driveLoaderElement(root, { ObserverImpl: FakeObserver });
    root.setState("error");
    assert.equal(await p, "error");
    assert.equal(root.clicks.length, 1);
    assert.equal(root.observerCount, 0);
  }

  // 5. check-timeout -> primary Continue button -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("check-timeout", {
      "check-timeout": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
    assert.equal(outcome, "ready");
    assert.deepEqual(root.clicks, ["check-timeout:primary"]);
    assert.equal(root.observerCount, 0);
  }

  // 6. check-timeout (Retry-only fallback) -> checking -> download-required -> downloading -> ready
  {
    const { root, FakeObserver } = createMockLoaderRoot("check-timeout", {
      "check-timeout": {
        any: (r) => {
          r.setState("checking");
          queueMicrotask(() => r.setState("download-required"));
        },
      },
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("ready"));
        },
      },
    });
    const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
    assert.equal(outcome, "ready");
    assert.deepEqual(root.clicks, ["check-timeout:any", "download-required:primary"]);
    assert.equal(root.observerCount, 0);
  }

  // 7. Mid-wait "released" during active download settles cleanly instead of hanging state.packing = true
  {
    const { root, FakeObserver } = createMockLoaderRoot("download-required", {
      "download-required": {
        primary: (r) => {
          r.setState("downloading");
          queueMicrotask(() => r.setState("released"));
        },
      },
    });
    const outcome = await driveLoaderElement(root, { ObserverImpl: FakeObserver });
    assert.equal(outcome, "released");
    assert.equal(root.observerCount, 0);
  }
});

test("snapshot-stamped multi-format export, byte-size formatter, and JSON recipe exporter stay immutable", async () => {
  assert.equal(formatByteSize(512), "512 B");
  assert.equal(formatByteSize(42_850), "42.9 KB");
  assert.equal(formatByteSize(1_450_000), "1.45 MB");

  const mutable = {
    sourceId: "mountain-landscape",
    sourceLabel: "Alpine Valley",
    formatId: "webp",
    quality: 88,
    width: 768,
    height: 429,
    recipe: createDefaultRecipe(),
  };

  let resolveEnc;
  const delivered = [];
  const p = exportCanvasWithSnapshot(
    {},
    mutable,
    {
      encode: () =>
        new Promise((res) => {
          resolveEnc = res;
        }),
      deliver: (blob, filename) => delivered.push({ blob, filename }),
    },
  );

  // Mutate state mid-encode to prove snapshot immutability
  mutable.sourceId = "fruit-still-life";
  mutable.formatId = "png";

  resolveEnc({
    blob: new Blob(["webp-bytes"], { type: "image/webp" }),
    requestedMime: "image/webp",
    actualMime: "image/webp",
    supported: true,
    bytes: 10,
  });
  const out = await p;
  assert.equal(out.sourceId, "mountain-landscape");
  assert.equal(out.filename, "photo-darkroom-mountain-landscape.webp");
  assert.equal(delivered[0].filename, "photo-darkroom-mountain-landscape.webp");

  // encodeCanvasBlob detects honest fallback when browser returns PNG instead of requested AVIF
  const fakeCanvas = {
    width: 10,
    height: 10,
    toBlob: (cb) => cb(new Blob(["png"], { type: "image/png" })),
  };
  const avifFallback = await encodeCanvasBlob(fakeCanvas, { mime: "image/avif", quality: 0.85 });
  assert.equal(avifFallback.supported, false);
  assert.equal(avifFallback.actualMime, "image/png");

  // JSON recipe serialization
  const recipeJson = formatDarkroomRecipeJson({
    exportedAt: "2026-11-28T22:40:00.000Z",
    sourceId: "mountain-landscape",
    sourceLabel: "Alpine Valley",
    naturalWidth: 1600,
    naturalHeight: 893,
    outputWidth: 768,
    outputHeight: 429,
    simulations: { lowLight: true, haze: true, curl: false },
    recipe: createDefaultRecipe(),
    timingsMs: { iat: 210, dehaze: 840 },
    readyStages: { iat: true, dehaze: true, uvdoc: false, esrgan: false },
    exportInfo: { formatId: "webp", mime: "image/webp", lossy: true, quality: 88, bytes: 95400 },
  });
  const parsed = JSON.parse(recipeJson);
  assert.equal(parsed.schema, "webai.photo-darkroom.v1");
  assert.equal(parsed.pipeline.stages.length, 4);
  assert.equal(parsed.pipeline.stages[0].modelId, IAT_MODEL_ID);
  assert.equal(parsed.pipeline.stages[1].modelId, DEHAZE_MODEL_ID);
  assert.equal(parsed.pipeline.stages[2].modelId, UVDOC_MODEL_ID);
  assert.equal(parsed.pipeline.stages[3].modelId, ESRGAN_MODEL_ID);
  assert.equal(parsed.pipeline.totalInferenceMs, 1050);
  assert.equal(parsed.export.formattedSize, "95.4 KB");
});

test("showcases/photo-darkroom/ satisfies full-bleed app-shell, zero hex, zero innerHTML, literal modelIds, exact data-lines, >=44px file input, reused workers, and 1080x720 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/photo-darkroom");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing model workers rather than duplicating worker.js",
  );

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "darkroom.js"), "utf8");
  const core = readFileSync(join(dir, "darkroom-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/photo-darkroom\/"/);
  assert.match(html, /<body class="app-shell">/, "must adopt Wave 10 full-bleed body.app-shell");
  assert.match(html, /class="studio-bar"/, "must adopt .studio-bar header");
  assert.doesNotMatch(
    html,
    /class="studio-pills"/,
    "must not clutter .studio-bar with pill badges",
  );
  assert.match(
    html,
    /id="studio-app-popover"[\s\S]*https:\/\/darkroom\.webai\.show/,
    "must keep standalone popover",
  );
  assert.ok(
    html.indexOf('class="studio-workspace"') < html.indexOf('id="models-section"'),
    "studio-workspace must sit above Engine & Local Models section",
  );
  assert.match(html, /<main[\s>][\s\S]*<\/main>/, "must include <main> landmark");
  assert.match(html, /class="skip-link/, "must include skip link");
  assert.match(html, /min-block-size:\s*44px/, "must enforce >=44px tap target height");
  assert.match(html, /min-inline-size:\s*44px/, "must enforce >=44px tap target width");
  assert.match(html, /lib\/show-code\.js/, "must wire lib/show-code.js");
  assert.match(html, /closedby="any"/, 'camera modal must use modern <dialog closedby="any">');

  // Accessible file input inside >=44x44px label (never hidden, never 1px .sr-only)
  assert.doesNotMatch(html, /type="file"[^>]*\bhidden\b/, "file input must not be hidden");
  assert.doesNotMatch(
    html,
    /type="file"[^>]*class="[^"]*sr-only/,
    "file input must not use 1px .sr-only",
  );

  // public/image-credit.js included exactly once
  const creditMatches = html.match(/public\/image-credit\.js/g) || [];
  assert.equal(
    creditMatches.length,
    1,
    "index.html must include public/image-credit.js exactly once",
  );

  // Zero raw hex, zero 999px pill soup, zero dashed outlines in <style>, darkroom.js, and darkroom-core.mjs
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    const css = m[1].replace(/\/\*[\s\S]*?\*\//g, "");
    assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "index.html <style> must contain zero raw hex");
    assert.doesNotMatch(css, /object-fit:\s*contain/, "canvas must not use object-fit: contain");
    assert.doesNotMatch(css, /border-radius:\s*999px/, "must not use 999px pill soup");
    assert.doesNotMatch(css, /\bdashed\b/, "must not use dashed upload/drop outlines");
  }
  assert.doesNotMatch(
    html,
    /<button[^>]*id="runPipelineBtn"[^>]*\bdisabled\b/,
    "primary restore CTA must start enabled on fresh visit",
  );
  assert.match(
    js,
    /triggerPrimaryAction\(\)/,
    "fresh-visit CTA must invoke loader.triggerPrimaryAction()",
  );
  assert.doesNotMatch(js, /#[0-9a-fA-F]{3,8}\b/, "darkroom.js must contain zero raw hex");
  assert.doesNotMatch(core, /#[0-9a-fA-F]{3,8}\b/, "darkroom-core.mjs must contain zero raw hex");

  // Zero .innerHTML assignments
  assert.doesNotMatch(html, /\.innerHTML\s*=/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/);
  assert.doesNotMatch(core, /\.innerHTML\s*=/);

  // Pin hygiene: zero direct version pins in showcase files
  assert.doesNotMatch(js, /@huggingface\/transformers@|onnxruntime-web@/);
  assert.doesNotMatch(core, /@huggingface\/transformers@|onnxruntime-web@/);
  assert.doesNotMatch(html, /@huggingface\/transformers@|onnxruntime-web@/);

  // Reused workers + literal modelId at all 4 createModelLoader call sites (NON_LITERAL_STAGE_PATTERNS safe)
  assert.match(js, /\.\.\/\.\.\/models\/iat-low-light-enhancement\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/microdehaze-image-dehazing\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/uvdoc-document-dewarping\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/real-esrgan-super-resolution\/worker\.js/);
  assert.match(js, /modelId:\s*"Pezhgorski\/IAT-ONNX"/);
  assert.match(js, /modelId:\s*"Vive-k-kumar\/micro-dehaze-net"/);
  assert.match(js, /modelId:\s*"PaddlePaddle\/UVDoc_onnx"/);
  assert.match(js, /modelId:\s*"SceneWorks\/real-esrgan-onnx"/);
  const nonLiteralModelIdRe =
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/;
  assert.doesNotMatch(
    js.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, ""),
    nonLiteralModelIdRe,
    "darkroom.js must declare literal modelId strings (NON_LITERAL_STAGE_PATTERNS)",
  );
  assert.doesNotMatch(
    core.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, ""),
    nonLiteralModelIdRe,
    "darkroom-core.mjs must declare literal modelId strings (NON_LITERAL_STAGE_PATTERNS)",
  );
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /pagehide/);
  assert.match(js, /fileInput\.disabled\s*=/);
  assert.match(js, /onDispose:/);
  assert.match(
    js,
    /!state\.packing/,
    "onStageReady must suppress auto-run while downloadPack is active",
  );
  assert.match(
    js,
    /prefixRecipe/,
    "runRestorationPipeline must composite only stages <= current stage",
  );
  assert.match(
    js,
    /upstreamDisposed/,
    "runRestorationPipeline must guard against earlier-stage mid-run release",
  );
  assert.match(
    html,
    /dialog\.camera-dialog\s*\{[^}]*overflow-y:\s*auto/s,
    "camera dialog must scroll cleanly on short mobile viewports",
  );

  // All 4 createModelLoader calls must set group: false so custom two-tier pack starters stay unique
  const groupFalseMatches = js.match(/group:\s*false/g) || [];
  assert.equal(groupFalseMatches.length, 4, "all 4 createModelLoader calls must pass group: false");

  // Verify exact complete-function/class data-lines boundaries on every Show the code disclosure
  const fileLineMap = {
    "./darkroom-core.mjs": core.split("\n"),
    "./darkroom.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.ok(
    showCodeMatches.length >= 4,
    "index.html must include >=4 Show the code disclosures with data-lines",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (async )?(function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio (1080x720)
  const thumbPath = join(ROOT, "showcases/thumbs/photo-darkroom.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/photo-darkroom.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 300_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
