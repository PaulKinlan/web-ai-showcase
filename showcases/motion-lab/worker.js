// Dedicated off-main-thread MediaPipe Tasks Vision classic worker for Motion Lab.
//
// Classic worker (module:false) because @mediapipe/tasks-vision's Emscripten WASM loader calls
// self.importScripts(), which module workers forbid. Dynamic import() is still supported in classic
// workers, so we load lib/worker-protocol.js and @mediapipe/tasks-vision@0.10.18 cleanly.
//
// Probing discipline: MediaPipe Tasks Vision's GPU delegate requires a working WebGL2 OffscreenCanvas
// context (not just navigator.gpu presence). We probe WebGL2 + WebGPU first, and automatically fall
// back to the CPU (XNNPACK WASM) delegate if GPU initialization or first inference fails.

const TASKS_VISION_VERSION = "0.10.18";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}`;
const PROTOCOL_URL = new URL("../../lib/worker-protocol.js", self.location.href).href;

let vision = null;
let resolver = null;
let task = null;
let taskClass = "";
let modelUrl = "";
let taskOptions = {};
let runningMode = "IMAGE";
let delegate = "CPU";
let lastTs = -1;

function webgl2ContextAvailable() {
  try {
    if (typeof globalThis.OffscreenCanvas === "undefined") return false;
    const c = new globalThis.OffscreenCanvas(2, 2);
    const gl = c.getContext("webgl2");
    return Boolean(gl && typeof gl.activeTexture === "function");
  } catch {
    return false;
  }
}

function webgl2HardwareAvailable() {
  try {
    if (typeof globalThis.OffscreenCanvas === "undefined") return false;
    const c = new globalThis.OffscreenCanvas(2, 2);
    const gl = c.getContext("webgl2");
    if (!gl || typeof gl.activeTexture !== "function") return false;
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    if (dbg) {
      const renderer = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || "");
      if (/swiftshader|llvmpipe|softpipe|software/i.test(renderer)) return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function gpuDelegateAvailable() {
  if (!webgl2HardwareAvailable()) return false;
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return true;
  try {
    return (await navigator.gpu.requestAdapter()) != null;
  } catch {
    return true;
  }
}

let modelAsset = null;

async function buildTask(del) {
  const TaskCtor = vision?.[taskClass];
  if (!TaskCtor) throw new Error(`Unknown MediaPipe task: ${taskClass}`);
  const inst = await TaskCtor.createFromOptions(resolver, {
    baseOptions: { ...(modelAsset || { modelAssetPath: modelUrl }), delegate: del },
    runningMode,
    ...taskOptions,
  });
  delegate = del;
  return inst;
}

function normalizeResult(res) {
  const gestures = res.gestures || [];
  const rawFaceLms = res.faceLandmarks || res.landmarks || [];
  return {
    landmarks: rawFaceLms.map((group) =>
      group.map((p) => ({
        x: p.x,
        y: p.y,
        z: p.z,
        ...(p.visibility != null ? { visibility: p.visibility } : {}),
      }))
    ),
    worldLandmarks: (res.worldLandmarks || []).map((group) =>
      group.map((p) => ({
        x: p.x,
        y: p.y,
        z: p.z,
        ...(p.visibility != null ? { visibility: p.visibility } : {}),
      }))
    ),
    handedness: res.handedness || res.handednesses || [],
    blendshapes: (res.faceBlendshapes || []).map((b) => ({
      categories: (b.categories || []).map((c) => ({
        index: c.index,
        score: c.score,
        categoryName: c.categoryName,
        displayName: c.displayName,
      })),
    })),
    matrixes: (res.facialTransformationMatrixes || []).map((m) => ({
      rows: m.rows,
      columns: m.columns,
      data: Array.from(m.data || []),
    })),
    gestures,
    top: gestures[0]?.[0] ?? null,
    delegate,
  };
}

function runSyncInference(bitmap, wantMode, tsMs) {
  if (taskClass === "GestureRecognizer") {
    return wantMode === "VIDEO" ? task.recognizeForVideo(bitmap, tsMs) : task.recognize(bitmap);
  }
  return wantMode === "VIDEO" ? task.detectForVideo(bitmap, tsMs) : task.detect(bitmap);
}

import(PROTOCOL_URL)
  .then(({ serveWorker, resolveMediaPipeModelAsset }) => {
    serveWorker({
      methods: {
        async load(payload, { onProgress }) {
          taskClass = String(payload?.taskClass || "");
          modelUrl = String(payload?.modelUrl || "");
          taskOptions = payload?.options || {};
          runningMode = payload?.runningMode || "IMAGE";
          if (!taskClass || !modelUrl) throw new Error("load: taskClass and modelUrl required");

          onProgress?.({ status: "initiate", file: modelUrl });
          vision ??= await import(CDN);
          if (!resolver) {
            try {
              resolver = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
            } catch {
              await new Promise((r) => setTimeout(r, 350));
              resolver = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
            }
          }
          modelAsset = await resolveMediaPipeModelAsset(modelUrl);
          try {
            task?.close?.();
          } catch {
            // Ignore prior task close failure.
          }
          task = null;

          const tryGpu = await gpuDelegateAvailable();
          if (tryGpu) {
            try {
              task = await buildTask("GPU");
            } catch {
              task = await buildTask("CPU");
            }
          } else {
            task = await buildTask("CPU");
          }
          onProgress?.({ status: "ready" });
          return { result: { delegate } };
        },

        async detect(payload, { signal }) {
          const { bitmap, mode: wantMode = "IMAGE", tsMs = 0 } = payload || {};
          try {
            if (!task) throw new Error(`${taskClass || "MediaPipe"} task not loaded`);
            if (signal.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
            if (runningMode !== wantMode) {
              await task.setOptions({ runningMode: wantMode });
              runningMode = wantMode;
            }
            let ts = typeof tsMs === "number" ? tsMs : performance.now();
            if (wantMode === "VIDEO") {
              if (ts <= lastTs) ts = lastTs + 1;
              lastTs = ts;
            }

            let raw;
            try {
              raw = runSyncInference(bitmap, wantMode, ts);
            } catch (err) {
              if (delegate === "GPU") {
                try {
                  task?.close?.();
                } catch {
                  // Ignore failed GPU task cleanup.
                }
                task = await buildTask("CPU");
                raw = runSyncInference(bitmap, wantMode, ts);
              } else if (
                /activeTexture|webgl/i.test(String(err?.message || err)) &&
                !webgl2ContextAvailable()
              ) {
                throw new Error(
                  "WebGL2 is disabled in this browser context — MediaPipe Tasks Vision requires WebGL2 for frame upload.",
                );
              } else {
                throw err;
              }
            }
            return { result: normalizeResult(raw) };
          } finally {
            try {
              bitmap?.close?.();
            } catch {
              // Already neutered.
            }
          }
        },
      },

      onDispose() {
        try {
          task?.close?.();
        } catch {
          // Ignore close failure.
        }
        task = null;
        vision = null;
        resolver = null;
      },
    });
  })
  .catch((err) => {
    self.postMessage({
      p: 1,
      kind: "error",
      error: {
        name: err?.name || "InitError",
        message: "worker bootstrap failed: " + String(err?.message ?? err),
      },
    });
  });
