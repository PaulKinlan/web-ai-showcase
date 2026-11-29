// MediaPipe ObjectDetector — genuine local inference in a classic Web Worker.
// Pinned runtime: @mediapipe/tasks-vision@0.10.18 (exact allowlisted version).
// Supports EfficientDet-Lite0 INT8 (4.60 MB), EfficientDet-Lite2 INT8 (7.52 MB), and
// EfficientDet-Lite0 Float32 (13.84 MB) with SHA-256 verification before task creation.

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";
const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const CACHE_NAME = "webai-mediapipe-models-v1";

const VARIANTS = {
  lite0_int8: {
    id: "lite0_int8",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
    bytes: 4602795,
    sha256: "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb",
  },
  lite2_int8: {
    id: "lite2_int8",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite",
    bytes: 7515971,
    sha256: "b3f50554cb0ea559e90328845f7d9ba4d13c8bff372914d24e06bc8bb72fa896",
  },
  lite0_fp32: {
    id: "lite0_fp32",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite",
    bytes: 13836895,
    sha256: "40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58",
  },
};

let vision = null;
let filesetResolver = null;
let detector = null;
let activeVariantId = null;
let activeRunningMode = "IMAGE";
let activeDelegate = "CPU";
let lastVideoTimestampMs = -1;

// MediaPipe routes an informational XNNPACK creation message through console.error.
// Reclassify only that single known non-error line without suppressing genuine errors.
const nativeConsoleError = console.error.bind(console);
console.error = (...args) => {
  if (String(args[0] || "").startsWith("INFO: Created TensorFlow Lite XNNPACK delegate")) {
    console.info(...args);
  } else {
    nativeConsoleError(...args);
  }
};

function checkWorkerWebGL() {
  if (typeof OffscreenCanvas === "undefined") {
    return {
      ok: false,
      reason: "OffscreenCanvas is unavailable in this worker; MediaPipe ObjectDetector requires WebGL.",
    };
  }
  try {
    const c = new OffscreenCanvas(1, 1);
    const gl = c.getContext("webgl2") || c.getContext("webgl");
    if (gl) {
      return { ok: true, version: gl instanceof WebGL2RenderingContext ? "webgl2" : "webgl" };
    }
    return {
      ok: false,
      reason:
        "WebGL is disabled or unavailable in this browser. MediaPipe ObjectDetector requires WebGL (or SwiftShader WebGL) and cannot run without it.",
    };
  } catch (err) {
    return {
      ok: false,
      reason: `WebGL context check failed: ${err?.message || String(err)}`,
    };
  }
}

async function sha256Hex(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchVerifiedArtifact(variant, onProgress) {
  const cache = "caches" in self ? await caches.open(CACHE_NAME) : null;
  if (cache) {
    const cached = await cache.match(variant.url);
    if (cached) {
      const bytes = await cached.arrayBuffer();
      if ((await sha256Hex(bytes)) === variant.sha256) {
        onProgress({
          status: "done",
          file: variant.url,
          loaded: bytes.byteLength,
          total: bytes.byteLength,
        });
        return bytes;
      }
      await cache.delete(variant.url);
    }
  }

  onProgress({ status: "initiate", file: variant.url });
  const response = await fetch(variant.url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Model download failed (${variant.id}): HTTP ${response.status}`);
  }
  const total = Number(response.headers.get("content-length")) || variant.bytes;
  const reader = response.body?.getReader();
  let loaded = 0;
  const chunks = [];
  if (reader) {
    let lastReport = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastReport >= 80 || loaded >= total) {
        lastReport = now;
        onProgress({
          status: "progress",
          file: variant.url,
          loaded,
          total,
          progress: total > 0 ? loaded / total : 0,
        });
      }
    }
  } else {
    const value = new Uint8Array(await response.arrayBuffer());
    chunks.push(value);
    loaded = value.byteLength;
  }

  const joined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  const digest = await sha256Hex(joined.buffer);
  if (digest !== variant.sha256) {
    throw new Error(
      `Model integrity mismatch for ${variant.id}: expected ${variant.sha256}, got ${digest}`,
    );
  }

  if (cache) {
    await cache.put(
      variant.url,
      new Response(joined.slice().buffer, {
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(joined.byteLength),
          "x-webai-sha256": variant.sha256,
        },
      }),
    );
  }

  onProgress({ status: "done", file: variant.url, loaded: joined.byteLength, total: joined.byteLength });
  return joined.buffer;
}

function buildDetectorOptions(opts = {}) {
  const out = {};
  if (Number.isFinite(Number(opts.scoreThreshold))) {
    out.scoreThreshold = Math.max(0.01, Math.min(0.99, Number(opts.scoreThreshold)));
  } else {
    out.scoreThreshold = 0.15;
  }
  if (Number.isFinite(Number(opts.maxResults)) && Number(opts.maxResults) > 0) {
    out.maxResults = Math.max(1, Math.min(100, Math.floor(Number(opts.maxResults))));
  } else {
    out.maxResults = 40;
  }
  const allow = Array.isArray(opts.categoryAllowlist)
    ? opts.categoryAllowlist.map((s) => String(s || "").trim()).filter(Boolean)
    : [];
  const deny = Array.isArray(opts.categoryDenylist)
    ? opts.categoryDenylist.map((s) => String(s || "").trim()).filter(Boolean)
    : [];
  // MediaPipe rejects setting both allowlist and denylist simultaneously.
  if (allow.length > 0) {
    out.categoryAllowlist = allow;
    out.categoryDenylist = [];
  } else if (deny.length > 0) {
    out.categoryAllowlist = [];
    out.categoryDenylist = deny;
  } else {
    out.categoryAllowlist = [];
    out.categoryDenylist = [];
  }
  return out;
}

function closeDetector() {
  try {
    detector?.close?.();
  } catch { /* already closed */ }
  detector = null;
  activeVariantId = null;
  lastVideoTimestampMs = -1;
}

import("/web-ai-showcase/lib/worker-protocol.js").then(({ serveWorker }) => {
  serveWorker({
    methods: {
      async configure(payload, { onProgress }) {
        const gl = checkWorkerWebGL();
        if (!gl.ok) throw new Error(gl.reason);

        const variantId = payload?.variantId && VARIANTS[payload.variantId]
          ? payload.variantId
          : "lite0_int8";
        const variant = VARIANTS[variantId];
        const runningMode = payload?.runningMode === "VIDEO" ? "VIDEO" : "IMAGE";

        const modelBytes = await fetchVerifiedArtifact(variant, onProgress);
        vision ??= await import(CDN);
        filesetResolver ??= await vision.FilesetResolver.forVisionTasks(WASM_ROOT);

        closeDetector();
        const taskOpts = buildDetectorOptions(payload);
        activeDelegate = "CPU";
        detector = await vision.ObjectDetector.createFromOptions(filesetResolver, {
          baseOptions: {
            modelAssetBuffer: new Uint8Array(modelBytes),
            delegate: activeDelegate,
          },
          runningMode,
          scoreThreshold: taskOpts.scoreThreshold,
          maxResults: taskOpts.maxResults,
          ...(taskOpts.categoryAllowlist.length ? { categoryAllowlist: taskOpts.categoryAllowlist } : {}),
          ...(taskOpts.categoryDenylist.length ? { categoryDenylist: taskOpts.categoryDenylist } : {}),
        });
        activeVariantId = variant.id;
        activeRunningMode = runningMode;
        lastVideoTimestampMs = -1;

        return {
          result: {
            variantId: variant.id,
            delegate: activeDelegate,
            webgl: gl.version,
            runningMode: activeRunningMode,
            artifactBytes: modelBytes.byteLength,
            artifactSha256: variant.sha256,
          },
        };
      },

      async updateOptions(payload) {
        if (!detector) throw new Error("ObjectDetector is not loaded yet.");
        const nextMode = payload?.runningMode === "VIDEO" ? "VIDEO" : payload?.runningMode === "IMAGE" ? "IMAGE" : activeRunningMode;
        const taskOpts = buildDetectorOptions(payload);
        await detector.setOptions({
          runningMode: nextMode,
          scoreThreshold: taskOpts.scoreThreshold,
          maxResults: taskOpts.maxResults,
          categoryAllowlist: taskOpts.categoryAllowlist,
          categoryDenylist: taskOpts.categoryDenylist,
        });
        activeRunningMode = nextMode;
        if (nextMode === "VIDEO") lastVideoTimestampMs = -1;
        return { result: { ok: true, runningMode: activeRunningMode } };
      },

      async detect(payload) {
        const bitmap = payload?.bitmap;
        if (!bitmap) throw new Error("detect requires a transferred ImageBitmap.");
        try {
          if (!detector) throw new Error("ObjectDetector is not loaded yet.");
          const wantMode = payload?.runningMode === "VIDEO" ? "VIDEO" : "IMAGE";
          const taskOpts = payload?.applyOptions ? buildDetectorOptions(payload) : null;

          if (wantMode !== activeRunningMode || taskOpts) {
            await detector.setOptions({
              runningMode: wantMode,
              ...(taskOpts || {}),
            });
            activeRunningMode = wantMode;
            if (wantMode === "VIDEO") lastVideoTimestampMs = -1;
          }

          const width = bitmap.width;
          const height = bitmap.height;
          const t0 = performance.now();
          let raw;
          if (activeRunningMode === "VIDEO") {
            const requestedTs = Number.isFinite(Number(payload?.timestampMs))
              ? Math.floor(Number(payload.timestampMs))
              : Math.floor(performance.now());
            const ts = requestedTs > lastVideoTimestampMs ? requestedTs : lastVideoTimestampMs + 1;
            lastVideoTimestampMs = ts;
            raw = detector.detectForVideo(bitmap, ts);
          } else {
            raw = detector.detect(bitmap);
          }
          const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;

          const detections = (raw?.detections || []).map((d) => ({
            boundingBox: d.boundingBox
              ? {
                originX: d.boundingBox.originX,
                originY: d.boundingBox.originY,
                width: d.boundingBox.width,
                height: d.boundingBox.height,
              }
              : null,
            categories: (d.categories || []).map((c) => ({
              score: c.score,
              index: c.index,
              categoryName: c.categoryName,
              displayName: c.displayName,
            })),
          }));

          return {
            result: {
              detections,
              inferenceMs,
              width,
              height,
              variantId: activeVariantId,
              delegate: activeDelegate,
              runningMode: activeRunningMode,
            },
          };
        } finally {
          bitmap.close?.();
        }
      },
    },

    onDispose() {
      closeDetector();
    },
  });
});
