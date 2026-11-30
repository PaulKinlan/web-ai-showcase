// Motion Lab Studio Controller (/showcases/motion-lab/, standalone PWA: motion.webai.show)
// Coordinates 4 off-main-thread MediaPipe Tasks Vision classic workers (~30 MB total):
//   1. Hand Landmarker (8 MB):      ../../models/hand-landmarker/worker.js
//   2. Face Landmarker (4 MB):      ../../models/face-landmarker/worker.js
//   3. Pose Landmarker (10 MB):     ../../models/pose-landmarker/worker.js
//   4. Gesture Recognizer (8 MB):   ../../models/gesture-recognizer/worker.js
//
// Zero DOM access at module top level so Node unit tests import WORKER_URLS, MediaPipeStageClient,
// createCamGuard, isDisposedError, drawMotionStage, and registerMotionLabWebMcpTools cleanly.

import { SupersededError, WorkerClient } from "../../lib/worker-protocol.js";
import {
  clamp,
  computePinchMetrics,
  computePostureMetrics,
  computeThereminParams,
  DEFAULT_DWELL_MS,
  DEFAULT_PINCH_THRESHOLD,
  formatMotionCsv,
  formatMotionJson,
  getSamplePlateById,
  HAND_CONNECTIONS,
  mapGestureAction,
  POSE_CONNECTIONS,
  SAMPLE_PLATES,
  STAGE_FACE_SIZE_MB,
  STAGE_FACE_URL,
  STAGE_GESTURE_SIZE_MB,
  STAGE_GESTURE_URL,
  STAGE_HAND_SIZE_MB,
  STAGE_HAND_URL,
  STAGE_POSE_SIZE_MB,
  STAGE_POSE_URL,
  stepDwellController,
  validateMediaFile,
} from "./motion-core.mjs";

export const WORKER_URLS = Object.freeze({
  hand: new URL("./worker.js", import.meta.url),
  face: new URL("./worker.js", import.meta.url),
  pose: new URL("./worker.js", import.meta.url),
  gesture: new URL("./worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe MediaPipe Worker Stage Client ─────────────────────────────

export class MediaPipeStageClient {
  constructor({ stageId, label, workerUrl, clientFactory = null }) {
    this.stageId = stageId;
    this.label = label;
    this.workerUrl = workerUrl;
    this._clientFactory = clientFactory;
    this.client = null;
    this.ready = false;
    this.delegate = "CPU";
    this.disposeSeq = 0;
    this._loadPromise = null;
    this._lastTs = 0;
  }

  _createClient() {
    if (this._clientFactory) {
      return this._clientFactory(this.workerUrl, {
        name: `motion-${this.stageId}`,
        module: false,
        maxInFlight: 1,
        maxQueue: 1,
      });
    }
    return new WorkerClient({
      url: this.workerUrl,
      name: `motion-${this.stageId}`,
      // Classic worker required because MediaPipe's FilesetResolver calls self.importScripts()
      module: false,
      maxInFlight: 1,
      maxQueue: 1,
    });
  }

  async load(onProgress) {
    if (this.ready && this.client) return { delegate: this.delegate };
    if (this._loadPromise) return this._loadPromise;

    const mySeq = this.disposeSeq;
    const client = this._createClient();
    this.client = client;

    this._loadPromise = (async () => {
      try {
        onProgress?.({ status: "initiate", file: this._modelUrlForStage() });
        await client.ready;
        if (mySeq !== this.disposeSeq || this.client !== client) {
          throw makeDisposedError(`${this.label} released during worker startup`);
        }

        if (this.stageId === "hand") {
          const { result } = await client.request(
            "load",
            {
              taskClass: "HandLandmarker",
              modelUrl: STAGE_HAND_URL,
              runningMode: "IMAGE",
              options: { numHands: 2, minHandDetectionConfidence: 0.3 },
            },
            { onProgress },
          );
          this.delegate = result?.delegate || "CPU";
        } else if (this.stageId === "face") {
          const { result } = await client.request(
            "load",
            {
              taskClass: "FaceLandmarker",
              modelUrl: STAGE_FACE_URL,
              runningMode: "IMAGE",
              options: {
                numFaces: 1,
                outputFaceBlendshapes: true,
                outputFacialTransformationMatrixes: true,
              },
            },
            { onProgress },
          );
          this.delegate = result?.delegate || "CPU";
        } else if (this.stageId === "pose") {
          const { result } = await client.request(
            "load",
            {
              taskClass: "PoseLandmarker",
              modelUrl: STAGE_POSE_URL,
              runningMode: "IMAGE",
              options: { numPoses: 1 },
            },
            { onProgress },
          );
          this.delegate = result?.delegate || "CPU";
        } else if (this.stageId === "gesture") {
          const { result } = await client.request(
            "load",
            {
              taskClass: "GestureRecognizer",
              modelUrl: STAGE_GESTURE_URL,
              runningMode: "IMAGE",
              options: { numHands: 1, minHandDetectionConfidence: 0.3 },
            },
            { onProgress },
          );
          this.delegate = result?.delegate || "CPU";
        }

        if (mySeq !== this.disposeSeq || this.client !== client) {
          throw makeDisposedError(`${this.label} released before ready`);
        }
        this.ready = true;
        return { delegate: this.delegate };
      } catch (err) {
        if (this.client === client) {
          this.ready = false;
          this.client = null;
          try {
            await client.terminate();
          } catch {
            // Ignore terminate cleanup failure.
          }
        }
        throw err;
      } finally {
        this._loadPromise = null;
      }
    })();

    return this._loadPromise;
  }

  _modelUrlForStage() {
    switch (this.stageId) {
      case "hand":
        return STAGE_HAND_URL;
      case "face":
        return STAGE_FACE_URL;
      case "pose":
        return STAGE_POSE_URL;
      case "gesture":
        return STAGE_GESTURE_URL;
      default:
        return "";
    }
  }

  async detectBitmap(bitmap, { mode = "IMAGE", tsMs = 0 } = {}) {
    if (!this.ready || !this.client) {
      try {
        bitmap?.close?.();
      } catch {
        // Already closed.
      }
      throw makeDisposedError(`${this.label} is not initialised yet.`);
    }

    const ts = mode === "VIDEO" ? (tsMs > this._lastTs ? tsMs : this._lastTs + 1) : 0;
    if (mode === "VIDEO") this._lastTs = ts;
    const reqOpts = {
      transfer: [bitmap],
      ...(mode === "VIDEO" ? { channel: "live" } : {}),
    };

    try {
      const resp = await this.client.request(
        "detect",
        { bitmap, mode, tsMs: ts },
        reqOpts,
      );
      if (resp?.result?.delegate) this.delegate = resp.result.delegate;
      return resp?.result || null;
    } catch (err) {
      try {
        bitmap?.close?.();
      } catch {
        // Already transferred or closed.
      }
      if (err instanceof SupersededError || err?.name === "AbortError") {
        return null;
      }
      throw err;
    }
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    this.ready = false;
    const c = this.client;
    this.client = null;
    if (c) {
      try {
        await c.terminate(reason);
      } catch {
        // Ignore termination failure.
      }
    }
  }
}

// ── User-Initiated Webcam Lifecycle Guard ────────────────────────────────────

export function createCamGuard({
  win = typeof window !== "undefined" ? window : null,
  getUserMedia = null,
} = {}) {
  let stream = null;
  let startGen = 0;
  let boundVideo = null;
  let boundPagehide = false;

  const stopTracks = (s) => {
    if (!s) return;
    for (const track of s.getTracks?.() || []) {
      try {
        track.stop();
      } catch {
        // Ignore stop errors.
      }
    }
  };

  const stop = () => {
    startGen += 1;
    if (boundVideo) {
      try {
        boundVideo.pause?.();
      } catch {
        // Ignore pause errors.
      }
      boundVideo.srcObject = null;
      boundVideo = null;
    }
    if (stream) {
      stopTracks(stream);
      stream = null;
    }
  };

  const ensurePagehide = () => {
    if (boundPagehide || !win || typeof win.addEventListener !== "function") return;
    boundPagehide = true;
    win.addEventListener("pagehide", stop);
  };

  const start = async (
    videoEl,
    constraints = { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } },
  ) => {
    ensurePagehide();
    stop();
    const myGen = ++startGen;
    const gum = getUserMedia ||
      ((c) => {
        if (!navigator?.mediaDevices?.getUserMedia) {
          return Promise.reject(
            new Error("Camera capture requires HTTPS and navigator.mediaDevices.getUserMedia."),
          );
        }
        return navigator.mediaDevices.getUserMedia(c);
      });

    let nextStream;
    try {
      nextStream = await gum(constraints);
    } catch (err) {
      if (myGen !== startGen) {
        return { aborted: true, stream: null };
      }
      throw err;
    }

    if (myGen !== startGen) {
      stopTracks(nextStream);
      return { aborted: true, stream: null };
    }

    stream = nextStream;
    boundVideo = videoEl || null;
    if (videoEl) {
      videoEl.srcObject = nextStream;
      try {
        await videoEl.play?.();
      } catch (err) {
        stop();
        throw err;
      }
      if (myGen !== startGen) {
        stop();
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream: nextStream };
  };

  return {
    start,
    stop,
    get isActive() {
      return stream !== null;
    },
    destroy() {
      stop();
      if (boundPagehide && win && typeof win.removeEventListener === "function") {
        win.removeEventListener("pagehide", stop);
        boundPagehide = false;
      }
    },
  };
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerMotionLabWebMcpTools(
  api,
  { nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;

  const toolDefs = [
    {
      name: "motion_lab_get_snapshot",
      description:
        "Return current Motion Lab model states, pinch/gesture metrics, ergonomic posture scores, Theremin parameters, and telemetry entry count.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "motion_lab_select_plate",
      description:
        "Switch Motion Lab to a bundled sample plate (hands-pinch, victory-sign, thumbs-up, face-smile, pose-yoga, pose-athlete, calibration-rig).",
      inputSchema: {
        type: "object",
        properties: {
          plateId: {
            type: "string",
            enum: SAMPLE_PLATES.map((p) => p.id),
          },
        },
        required: ["plateId"],
      },
      execute: async ({ plateId } = {}) => api.selectPlate(plateId),
    },
    {
      name: "motion_lab_run_frame",
      description:
        "Run all ready MediaPipe workers (Hand, Face, Pose, Gesture) on the active frame and return live kinematics.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.runActiveFrame(),
    },
    {
      name: "motion_lab_export_telemetry",
      description: "Export Motion Lab posture & kinematics log as formula-safe CSV or JSON.",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["csv", "json"] },
        },
        required: ["kind"],
      },
      execute: async ({ kind } = {}) => api.buildExport(kind),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate name.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch {
      // Ignore abort errors.
    }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch {
          // Ignore unregister errors.
        }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });
  return { registered, controller: ac, cleanup };
}

// ── Pure-DOM & Token-Probed HiDPI Canvas Helpers (Zero Raw Hex) ──────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function resolveTokenRgb(tokenName, fallbackCss = "rgb(63 53 232)") {
  const cs = getComputedStyle(document.documentElement);
  const val = cs.getPropertyValue(tokenName).trim() || fallbackCss;
  const probe = document.createElement("canvas");
  probe.width = 1;
  probe.height = 1;
  const pctx = probe.getContext("2d");
  if (!pctx) return [63, 53, 232];
  pctx.fillStyle = val;
  pctx.fillRect(0, 0, 1, 1);
  const d = pctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

function rgbStr(rgb, alpha = 1) {
  return alpha >= 1
    ? `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]})`
    : `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]} / ${alpha})`;
}

function hasFileTransfer(ev) {
  const dt = ev.dataTransfer;
  if (!dt) return false;
  const types = dt.types;
  if (types && typeof types.includes === "function") return types.includes("Files");
  if (types && typeof types.contains === "function") return types.contains("Files");
  return Boolean(dt.files && dt.files.length > 0);
}

const pendingBlobUrls = new Set();

function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 60_000);
}

function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingBlobUrls.clear();
}

export function drawCalibrationPlate(canvas, { pulsePhase = 0 } = {}) {
  const w = 960;
  const h = 640;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const rgbRaised = resolveTokenRgb("--bg-raised", "rgb(255 255 255)");
  const rgbSecondary = resolveTokenRgb("--bg-secondary", "rgb(242 239 232)");
  const rgbBorder = resolveTokenRgb("--border", "rgb(226 221 211)");
  const rgbInk = resolveTokenRgb("--color", "rgb(25 24 22)");
  const rgbMuted = resolveTokenRgb("--muted", "rgb(87 83 78)");
  const rgbAccent = resolveTokenRgb("--accent", "rgb(63 53 232)");
  const rgbGood = resolveTokenRgb("--good", "rgb(21 108 50)");
  const cs = getComputedStyle(document.documentElement);
  const fontMono = cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";

  ctx.fillStyle = rgbStr(rgbSecondary);
  ctx.fillRect(0, 0, w, h);

  // Subtle calibration grid
  ctx.strokeStyle = rgbStr(rgbBorder, 0.85);
  ctx.lineWidth = 1;
  for (let x = 40; x < w; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = 40; y < h; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Ergonomic posture plumb axis
  ctx.strokeStyle = rgbStr(rgbGood, 0.7);
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 6]);
  ctx.beginPath();
  ctx.moveTo(w * 0.32, 70);
  ctx.lineTo(w * 0.32, h - 70);
  ctx.stroke();
  ctx.setLineDash([]);

  // Synthetic kinematic spine & shoulders rig
  const shY = 230;
  const headY = 135;
  ctx.strokeStyle = rgbStr(rgbAccent);
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(w * 0.23, shY);
  ctx.lineTo(w * 0.41, shY);
  ctx.moveTo(w * 0.32, shY);
  ctx.lineTo(w * 0.32, 430);
  ctx.moveTo(w * 0.32, shY);
  ctx.lineTo(w * 0.32 + 12, headY);
  ctx.stroke();

  for (const [px, py] of [[w * 0.23, shY], [w * 0.41, shY], [w * 0.32, headY], [w * 0.32, 430]]) {
    ctx.beginPath();
    ctx.arc(px, py, 8, 0, Math.PI * 2);
    ctx.fillStyle = rgbStr(rgbRaised);
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = rgbStr(rgbAccent);
    ctx.stroke();
  }

  // Pinch reticle target on the right
  const cx = w * 0.7;
  const cy = h * 0.48;
  const radius = 58 + Math.sin(pulsePhase) * 6;
  ctx.strokeStyle = rgbStr(rgbAccent, 0.75);
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, 18, 0, Math.PI * 2);
  ctx.fillStyle = rgbStr(rgbGood, 0.22);
  ctx.fill();
  ctx.strokeStyle = rgbStr(rgbGood);
  ctx.stroke();

  ctx.font = `600 15px ${fontMono}`;
  ctx.fillStyle = rgbStr(rgbInk);
  ctx.fillText("SPATIAL CALIBRATION RIG · 0-PERSON PROCEDURAL PLATE", 36, 44);
  ctx.font = `500 13px ${fontMono}`;
  ctx.fillStyle = rgbStr(rgbMuted);
  ctx.fillText(
    "Select a sample photo above, drop an image/video, or start Live Webcam.",
    36,
    h - 26,
  );
}

export function drawMotionStage(
  canvas,
  source,
  {
    mirror = false,
    handResult = null,
    faceResult = null,
    poseResult = null,
    pinch = null,
    posture = null,
    dwellProgress = 0,
    overlays = { skeleton: true, posture: true, pinch: true, hud: true },
    plateKind = "image",
  } = {},
) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  if (plateKind === "procedural" && !source) {
    drawCalibrationPlate(canvas);
    return;
  }
  if (!source) return;

  const w = source.naturalWidth || source.videoWidth || source.width || 960;
  const h = source.naturalHeight || source.videoHeight || source.height || 640;
  if (!w || !h) return;

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const rgbAccent = resolveTokenRgb("--accent", "rgb(63 53 232)");
  const rgbGood = resolveTokenRgb("--good", "rgb(21 108 50)");
  const rgbWarn = resolveTokenRgb("--warn", "rgb(138 90 0)");
  const rgbBad = resolveTokenRgb("--bad", "rgb(180 35 24)");
  const rgbRaised = resolveTokenRgb("--bg-raised", "rgb(255 255 255)");
  const rgbInk = resolveTokenRgb("--color", "rgb(25 24 22)");
  const cs = getComputedStyle(document.documentElement);
  const fontMono = cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";

  ctx.save();
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(source, 0, 0, w, h);
  } else {
    ctx.drawImage(source, 0, 0, w, h);
  }
  ctx.restore();

  const X = (x) => (mirror ? 1 - x : x) * w;
  const Y = (y) => y * h;
  const lw = Math.max(2, w / 320);
  const r = Math.max(3, w / 210);

  if (overlays.skeleton) {
    // 1. Pose 33-point skeleton
    for (const pose of poseResult?.landmarks || []) {
      ctx.strokeStyle = rgbStr(rgbAccent, 0.85);
      ctx.lineWidth = lw * 1.15;
      ctx.lineCap = "round";
      for (const [a, b] of POSE_CONNECTIONS) {
        const pa = pose[a];
        const pb = pose[b];
        if (!pa || !pb || (pa.visibility ?? 1) < 0.4 || (pb.visibility ?? 1) < 0.4) continue;
        ctx.beginPath();
        ctx.moveTo(X(pa.x), Y(pa.y));
        ctx.lineTo(X(pb.x), Y(pb.y));
        ctx.stroke();
      }
      for (const p of pose) {
        if ((p.visibility ?? 1) < 0.4) continue;
        ctx.beginPath();
        ctx.arc(X(p.x), Y(p.y), r, 0, Math.PI * 2);
        ctx.fillStyle = rgbStr(rgbRaised);
        ctx.fill();
        ctx.lineWidth = lw * 0.9;
        ctx.strokeStyle = rgbStr(rgbAccent);
        ctx.stroke();
      }
    }

    // 2. Face 478-point contour cloud
    for (const facePts of faceResult?.landmarks || []) {
      ctx.fillStyle = rgbStr(rgbGood, 0.72);
      const pr = Math.max(1.2, w / 520);
      for (let i = 0; i < facePts.length; i += 2) {
        const p = facePts[i];
        ctx.beginPath();
        ctx.arc(X(p.x), Y(p.y), pr, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 3. Hand 21-point skeleton
    const hands = handResult?.landmarks || [];
    for (let hi = 0; hi < hands.length; hi++) {
      const hand = hands[hi];
      const strokeRgb = hi === 0 ? rgbGood : rgbWarn;
      ctx.strokeStyle = rgbStr(strokeRgb, 0.95);
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      for (const [a, b] of HAND_CONNECTIONS) {
        if (!hand[a] || !hand[b]) continue;
        ctx.beginPath();
        ctx.moveTo(X(hand[a].x), Y(hand[a].y));
        ctx.lineTo(X(hand[b].x), Y(hand[b].y));
        ctx.stroke();
      }
      for (const p of hand) {
        ctx.beginPath();
        ctx.arc(X(p.x), Y(p.y), r * 0.9, 0, Math.PI * 2);
        ctx.fillStyle = rgbStr(rgbRaised);
        ctx.fill();
        ctx.strokeStyle = rgbStr(strokeRgb);
        ctx.stroke();
      }
    }
  }

  // 4. Ergonomic Posture Vectors (Plumb line + Neck Inclination + Shoulder Level)
  if (overlays.posture && posture?.detected && posture.anchors) {
    const { headAnchor, shoulderMid, leftShoulder, rightShoulder } = posture.anchors;
    const tierRgb = posture.tier === "good" ? rgbGood : posture.tier === "warn" ? rgbWarn : rgbBad;
    const sx = X(shoulderMid.x);
    const sy = Y(shoulderMid.y);
    const hx = X(headAnchor.x);
    const hy = Y(headAnchor.y);

    // Vertical plumb reference
    ctx.strokeStyle = rgbStr(rgbRaised, 0.9);
    ctx.lineWidth = lw;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx, Math.max(12, hy - 20));
    ctx.stroke();
    ctx.setLineDash([]);

    // Actual neck vector
    ctx.strokeStyle = rgbStr(tierRgb);
    ctx.lineWidth = lw * 1.6;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(hx, hy);
    ctx.stroke();

    if (leftShoulder && rightShoulder) {
      ctx.strokeStyle = rgbStr(tierRgb, 0.9);
      ctx.lineWidth = lw * 1.4;
      ctx.beginPath();
      ctx.moveTo(X(leftShoulder.x), Y(leftShoulder.y));
      ctx.lineTo(X(rightShoulder.x), Y(rightShoulder.y));
      ctx.stroke();
    }
  }

  // 5. Air-Pinch Reticle & Dwell Ring
  if (overlays.pinch && pinch?.detected && pinch.cursor) {
    const cx = pinch.cursor.x * w;
    const cy = pinch.cursor.y * h;
    const radius = Math.max(16, w / 34);

    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fillStyle = pinch.isPinching ? rgbStr(rgbGood, 0.28) : rgbStr(rgbAccent, 0.14);
    ctx.fill();
    ctx.lineWidth = lw * 1.3;
    ctx.strokeStyle = pinch.isPinching ? rgbStr(rgbGood) : rgbStr(rgbAccent);
    ctx.stroke();

    if (dwellProgress > 0) {
      ctx.beginPath();
      ctx.arc(
        cx,
        cy,
        radius + 5,
        -Math.PI / 2,
        -Math.PI / 2 + Math.PI * 2 * clamp(dwellProgress, 0, 1),
      );
      ctx.lineWidth = lw * 1.5;
      ctx.strokeStyle = rgbStr(rgbGood);
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(4, radius * 0.26), 0, Math.PI * 2);
    ctx.fillStyle = pinch.isPinching ? rgbStr(rgbGood) : rgbStr(rgbAccent);
    ctx.fill();
  }

  // 6. Lightweight Kinematics Corner Badge
  if (overlays.hud && (posture?.detected || pinch?.detected)) {
    const parts = [];
    if (pinch?.detected) {
      parts.push(
        pinch.isPinching ? `PINCH ${pinch.pinchRatio}` : `OPEN ${pinch.pinchRatio}`,
      );
    }
    if (posture?.detected) {
      parts.push(`NECK ${posture.neckInclinationDeg}° · SCORE ${posture.score}`);
    }
    if (parts.length) {
      const text = parts.join("  |  ");
      const fontSize = Math.max(12, Math.round(w / 62));
      ctx.font = `600 ${fontSize}px ${fontMono}`;
      const tw = ctx.measureText(text).width + 20;
      const bh = fontSize + 14;
      ctx.fillStyle = rgbStr(rgbRaised, 0.9);
      ctx.fillRect(12, 12, tw, bh);
      ctx.strokeStyle = rgbStr(rgbInk, 0.25);
      ctx.lineWidth = 1;
      ctx.strokeRect(12, 12, tw, bh);
      ctx.fillStyle = rgbStr(rgbInk);
      ctx.textBaseline = "middle";
      ctx.fillText(text, 22, 12 + bh * 0.5);
    }
  }
}

export function drawThereminScope(canvas, { analyser = null, theremin = null, muted = true } = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || 420));
  const cssH = 96;
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const rgbRaised = resolveTokenRgb("--bg-raised", "rgb(255 255 255)");
  const rgbBorder = resolveTokenRgb("--border", "rgb(226 221 211)");
  const rgbAccent = resolveTokenRgb("--accent", "rgb(63 53 232)");
  const rgbGood = resolveTokenRgb("--good", "rgb(21 108 50)");
  const rgbMuted = resolveTokenRgb("--muted", "rgb(87 83 78)");
  const cs = getComputedStyle(document.documentElement);
  const fontMono = cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = rgbStr(rgbRaised);
  ctx.fillRect(0, 0, cssW, cssH);

  // Center baseline
  ctx.strokeStyle = rgbStr(rgbBorder);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, cssH * 0.5);
  ctx.lineTo(cssW, cssH * 0.5);
  ctx.stroke();

  if (analyser && !muted) {
    const buf = new Uint8Array(analyser.fftSize);
    analyser.getByteTimeDomainData(buf);
    ctx.strokeStyle = rgbStr(rgbGood);
    ctx.lineWidth = 2;
    ctx.beginPath();
    const step = cssW / buf.length;
    for (let i = 0; i < buf.length; i++) {
      const v = buf[i] / 128.0 - 1.0;
      const y = cssH * 0.5 + v * (cssH * 0.42);
      if (i === 0) ctx.moveTo(0, y);
      else ctx.lineTo(i * step, y);
    }
    ctx.stroke();
  } else {
    // Draw harmonic preview curve when muted so visitor sees pitch & vibrato mapping
    const freq = theremin?.frequencyHz || 261.63;
    const amp = theremin ? 0.14 + theremin.aperture * 0.24 : 0.16;
    const cycles = clamp(freq / 95, 1.5, 10);
    ctx.strokeStyle = rgbStr(rgbAccent, muted ? 0.5 : 0.9);
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 0; x <= cssW; x += 2) {
      const t = x / cssW;
      const env = 1 + (theremin?.vibratoDepthHz || 0) * 0.02 * Math.sin(t * Math.PI * 6);
      const y = cssH * 0.5 + Math.sin(t * Math.PI * 2 * cycles * env) * (cssH * amp);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.font = `600 10.5px ${fontMono}`;
  ctx.fillStyle = rgbStr(rgbMuted);
  const label = muted
    ? `MUTED PREVIEW · ${theremin?.noteName || "C4"} (${theremin?.frequencyHz || 261.6} Hz)`
    : `LIVE AUDIO · ${theremin?.noteName || "C4"} (${theremin?.frequencyHz || 261.6} Hz) · LP ${
      theremin?.cutoffHz || 1200
    } Hz`;
  ctx.fillText(label, 10, 15);
  ctx.restore();
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initMotionLab({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  if (
    typeof globalThis.location !== "undefined" &&
    new URLSearchParams(globalThis.location.search).get("standalone") === "1"
  ) {
    document.documentElement.dataset.hostMode = "standalone";
  }

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const sampleStripEl = $("sampleStrip");
  const sampleCreditsEl = $("sampleCredits");
  const mediaFileInput = $("mediaFileInput");
  const webcamBtn = $("webcamBtn");
  const runAllBtn = $("runAllBtn");
  const videoBar = $("videoBar");
  const videoPlayBtn = $("videoPlayBtn");
  const videoStepBtn = $("videoStepBtn");
  const videoMetaEl = $("videoMeta");

  const statusEl = $("motionStatus");
  const motionProgress = $("motionProgress");
  const sourceMetaPill = $("sourceMetaPill");
  const gestureBeacon = $("gestureBeacon");
  const quickNeckOut = $("quickNeckOut");
  const quickPinchOut = $("quickPinchOut");
  const quickScoreOut = $("quickScoreOut");
  const diagFpsEl = $("diagFps");
  const diagPinchEl = $("diagPinch");
  const diagNeckEl = $("diagNeck");
  const diagTiltEl = $("diagTilt");
  const diagSynthEl = $("diagSynth");

  const workspaceFrame = $("workspaceFrame");
  const stageCanvas = $("motionCanvas");
  const stageVideo = $("motionVideo");
  const spatialOverlay = $("spatialOverlay");
  const airTargetHighlight = $("airTargetHighlight");
  const airTargetSnapshot = $("airTargetSnapshot");
  const airTargetMute = $("airTargetMute");
  const airFilterSlider = $("airFilterSlider");
  const airFilterOut = $("airFilterOut");
  const airSliderWrap = $("airSliderWrap");

  const toggleOverlaySkel = $("toggleOverlaySkel");
  const toggleOverlayPosture = $("toggleOverlayPosture");
  const toggleOverlayPinch = $("toggleOverlayPinch");
  const toggleOverlayHud = $("toggleOverlayHud");

  const blendGridEl = $("blendGrid");
  const gestureReadoutEl = $("gestureReadout");
  const tabAirBtn = $("tabAirBtn");
  const tabPostureBtn = $("tabPostureBtn");
  const tabThereminBtn = $("tabThereminBtn");
  const panelAir = $("panelAir");
  const panelPosture = $("panelPosture");
  const panelTheremin = $("panelTheremin");

  // Instrument 1 controls
  const pinchThresholdInput = $("pinchThresholdInput");
  const pinchThresholdOut = $("pinchThresholdOut");
  const dwellMsInput = $("dwellMsInput");
  const dwellMsOut = $("dwellMsOut");
  const mirrorCamToggle = $("mirrorCamToggle");
  const airActionLog = $("airActionLog");

  // Instrument 2 controls
  const postureVerdictCard = $("postureVerdictCard");
  const postureVerdictTitle = $("postureVerdictTitle");
  const postureVerdictCue = $("postureVerdictCue");
  const postureNeckOut = $("postureNeckOut");
  const postureTiltOut = $("postureTiltOut");
  const postureLeanOut = $("postureLeanOut");
  const postureScoreOut = $("postureScoreOut");
  const postureAlertToggle = $("postureAlertToggle");
  const pipToggleBtn = $("pipToggleBtn");
  const logSnapshotBtn = $("logSnapshotBtn");
  const autoLogToggle = $("autoLogToggle");
  const telemetryBody = $("telemetryBody");
  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");

  // Instrument 3 controls
  const synthMuteBtn = $("synthMuteBtn");
  const synthAuditionBtn = $("synthAuditionBtn");
  const synthScaleSelect = $("synthScaleSelect");
  const synthWaveSelect = $("synthWaveSelect");
  const synthCanvas = $("synthCanvas");
  const synthFreqOut = $("synthFreqOut");
  const synthCutoffOut = $("synthCutoffOut");
  const synthVibOut = $("synthVibOut");

  const clients = {
    hand: new MediaPipeStageClient({
      stageId: "hand",
      label: "Stage 1 · Hand Landmarker",
      workerUrl: WORKER_URLS.hand,
    }),
    face: new MediaPipeStageClient({
      stageId: "face",
      label: "Stage 2 · Face Landmarker",
      workerUrl: WORKER_URLS.face,
    }),
    pose: new MediaPipeStageClient({
      stageId: "pose",
      label: "Stage 3 · Pose Landmarker",
      workerUrl: WORKER_URLS.pose,
    }),
    gesture: new MediaPipeStageClient({
      stageId: "gesture",
      label: "Stage 4 · Gesture Recognizer",
      workerUrl: WORKER_URLS.gesture,
    }),
  };

  const STAGE_LABELS = {
    hand: "Hand Landmarker",
    face: "Face Landmarker",
    pose: "Pose Landmarker",
    gesture: "Gesture Recognizer",
  };

  const state = {
    plateId: SAMPLE_PLATES[0].id,
    sourceKind: "image", // "image" | "video" | "webcam" | "procedural"
    sourceName: SAMPLE_PLATES[0].label,
    imageEl: null,
    mediaObjectUrl: null,
    camOn: false,
    videoPlaying: false,
    hasInputError: false,
    inputErrorMsg: null,

    mirror: true,
    stageHighlight: false,
    overlays: {
      skeleton: true,
      posture: true,
      pinch: true,
      hud: true,
    },

    pinchThreshold: DEFAULT_PINCH_THRESHOLD,
    dwellMs: DEFAULT_DWELL_MS,
    dwellState: null,
    dwellProgress: 0,
    lastPinch: null,
    lastPosture: null,
    lastGesture: null,
    lastTheremin: computeThereminParams({}),
    lastResults: { hand: null, face: null, pose: null, gesture: null },
    lastGestureActionMs: 0,
    lastAutoLogMs: 0,
    lastAlertMs: 0,
    badPostureSinceMs: null,

    activeTab: "air-pinch",
    telemetryLog: [],
    actionLog: [],

    ready: { hand: false, face: false, pose: false, gesture: false },
    stageSnap: { hand: null, face: null, pose: null, gesture: null },
    stageInfo: { hand: null, face: null, pose: null, gesture: null },
    timings: { handMs: null, faceMs: null, poseMs: null, gestureMs: null, totalMs: null },
    packSnap: null,
    packing: false,
    pendingAnalyze: false,

    sourceSeq: 0,
    frameInFlight: false,
    rafId: null,
    usingRvfc: false,
    autoRunTimer: null,

    // Web Audio Theremin (strictly user-initiated, mute by default)
    audioMuted: true,
    audioCtx: null,
    oscMain: null,
    oscSub: null,
    lfoOsc: null,
    lfoGain: null,
    filterNode: null,
    gainNode: null,
    analyser: null,
    auditionTimer: null,

    // Document PiP
    pipWindow: null,
    pipRefs: null,
  };

  const camGuard = createCamGuard();
  const loaders = {};
  let packBar = null;

  function anyStageReady() {
    return state.ready.hand || state.ready.face || state.ready.pose || state.ready.gesture;
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Media input error.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function setInlineProgress(pct) {
    if (!motionProgress) return;
    if (pct === null || pct === undefined) {
      motionProgress.hidden = true;
      motionProgress.value = 0;
      return;
    }
    motionProgress.hidden = false;
    if (pct === "indeterminate") {
      motionProgress.removeAttribute("value");
    } else {
      motionProgress.value = clamp(Math.round(pct), 0, 100);
    }
  }

  function computePackProgressPct(packSnap) {
    if (
      typeof packSnap?.progress?.percent === "number" && Number.isFinite(packSnap.progress.percent)
    ) {
      return clamp(Math.round(packSnap.progress.percent), 0, 100);
    }
    const list = packSnap?.loaders || [];
    if (!list.length) return null;
    let sum = 0;
    let anyProgress = false;
    for (const l of list) {
      if (l?.isReady || l?.state === "ready") {
        sum += 100;
        anyProgress = true;
      } else if (typeof l?.progress?.ratio === "number" && Number.isFinite(l.progress.ratio)) {
        sum += clamp(Math.round(l.progress.ratio * 100), 0, 100);
        anyProgress = true;
      }
    }
    return anyProgress ? Math.round(sum / list.length) : null;
  }

  function waitUntilSettled(target, { timeoutMs = 4000 } = {}) {
    return new Promise((resolve) => {
      const snap = target?.getSnapshot?.();
      if (!snap || snap.state !== "checking") {
        resolve(snap || null);
        return;
      }
      let unsub = null;
      let timer = null;
      const finish = (s) => {
        if (timer) clearTimeout(timer);
        unsub?.();
        resolve(s);
      };
      timer = setTimeout(() => finish(target.getSnapshot?.() || null), timeoutMs);
      unsub = target.subscribe?.((next) => {
        if (next && next.state !== "checking") finish(next);
      });
    });
  }

  function pushActionLog(msg) {
    const stamp = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    state.actionLog.unshift(`${stamp} · ${msg}`);
    if (state.actionLog.length > 8) state.actionLog.length = 8;
    renderActionLog();
  }

  function renderActionLog() {
    if (!state.actionLog.length) {
      airActionLog.replaceChildren(
        el("li", {
          textContent: "Pinch or dwell over any Spatial DOM target above to log actions.",
        }),
      );
      return;
    }
    airActionLog.replaceChildren(...state.actionLog.map((line) => el("li", { textContent: line })));
  }

  function syncControls() {
    const readyAny = anyStageReady();
    const pSnap = state.packSnap || packBar?.getSnapshot?.() || null;

    if (state.hasInputError) {
      runAllBtn.disabled = true;
      runAllBtn.textContent = "Analyze Frame";
    } else if (state.packing) {
      runAllBtn.disabled = true;
      const pct = computePackProgressPct(pSnap);
      runAllBtn.textContent = pct != null && pct > 0
        ? `Loading Models (${pct}%)…`
        : "Loading Models…";
    } else if (!readyAny) {
      runAllBtn.disabled = false;
      const cachedOnly = Boolean(
        pSnap && (pSnap.primaryAction?.kind === "load" ||
          (pSnap.downloadCount === 0 && pSnap.releasedCount > 0)),
      );
      if (cachedOnly) {
        runAllBtn.textContent = state.camOn
          ? "Reload AI Tracking (0 B)"
          : "Load Models & Analyze (0 B)";
      } else if (pSnap?.state === "partial-error" || pSnap?.primaryAction?.kind === "retry") {
        runAllBtn.textContent = state.camOn
          ? "Retry AI Tracking (~30 MB)"
          : "Retry AI & Analyze (~30 MB)";
      } else {
        const mb = pSnap?.remainingDownloadMB > 0 ? Math.round(pSnap.remainingDownloadMB) : 30;
        runAllBtn.textContent = state.camOn
          ? `Enable AI Tracking (~${mb} MB)`
          : `Enable AI & Analyze (~${mb} MB)`;
      }
    } else if (state.camOn) {
      runAllBtn.disabled = true;
      runAllBtn.textContent = "Live Tracking Active";
    } else {
      runAllBtn.disabled = false;
      runAllBtn.textContent = "Analyze Frame";
    }

    webcamBtn.textContent = state.camOn ? "Stop Webcam" : "Start Webcam";
    webcamBtn.setAttribute("aria-pressed", String(state.camOn));

    videoBar.hidden = state.sourceKind !== "video";
    videoPlayBtn.textContent = state.videoPlaying ? "Pause Video" : "Play Video";

    airTargetHighlight.setAttribute("aria-pressed", String(state.stageHighlight));
    airTargetMute.setAttribute("aria-pressed", String(!state.audioMuted));
    airTargetMute.querySelector("span").textContent = state.audioMuted
      ? "Audio: Muted"
      : "Audio: Live";

    synthMuteBtn.textContent = state.audioMuted ? "Unmute Theremin Synth" : "Mute Theremin Synth";
    synthMuteBtn.setAttribute("aria-pressed", String(!state.audioMuted));

    const pipSupported = typeof window !== "undefined" && Boolean(window.documentPictureInPicture);
    pipToggleBtn.textContent = state.pipWindow
      ? "Close Floating Posture PiP"
      : pipSupported
      ? "Float Posture Coach (PiP)"
      : "Posture PiP (Chromium only)";

    exportCsvBtn.disabled = false;
    exportJsonBtn.disabled = false;

    for (const btn of sampleStripEl.querySelectorAll("button[data-plate-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.plateId === state.plateId));
    }
  }

  function selectTab(tabId) {
    state.activeTab = tabId;
    const map = [
      ["air-pinch", tabAirBtn, panelAir],
      ["posture", tabPostureBtn, panelPosture],
      ["theremin", tabThereminBtn, panelTheremin],
    ];
    for (const [id, btn, panel] of map) {
      const active = id === tabId;
      btn.setAttribute("aria-selected", String(active));
      panel.hidden = !active;
    }
    if (tabId === "theremin") {
      drawThereminScope(synthCanvas, {
        analyser: state.analyser,
        theremin: state.lastTheremin,
        muted: state.audioMuted,
      });
    }
  }

  function renderSampleCredits() {
    const seen = new Map();
    for (const p of SAMPLE_PLATES) {
      if (p.kind !== "image" || !p.attribution) continue;
      if (!seen.has(p.sourceUrl)) seen.set(p.sourceUrl, p);
    }
    const nodes = [document.createTextNode("Sample photos: ")];
    const items = [...seen.values()];
    items.forEach((p, idx) => {
      if (idx > 0) nodes.push(document.createTextNode(" · "));
      nodes.push(document.createTextNode(`${p.attribution} `));
      if (p.sourceUrl) {
        nodes.push(
          el("a", {
            href: p.sourceUrl,
            target: "_blank",
            rel: "noopener noreferrer",
            textContent: "↗",
            "aria-label": `Wikimedia Commons source for ${p.label}`,
          }),
        );
      }
    });
    nodes.push(document.createTextNode(" · "));
    nodes.push(el("a", { href: "../../image-credits/", textContent: "All image credits" }));
    sampleCreditsEl.replaceChildren(...nodes);
  }

  function renderDiagnostics() {
    if (state.timings.totalMs != null) {
      const fps = state.timings.totalMs > 0
        ? Math.min(60, Math.round(1000 / state.timings.totalMs))
        : 60;
      diagFpsEl.textContent = `${fps} fps · ${state.timings.totalMs} ms`;
    } else {
      diagFpsEl.textContent = "–";
    }

    if (state.lastPinch?.detected) {
      const pinchLabel = state.lastPinch.isPinching
        ? `PINCH (${state.lastPinch.pinchRatio})`
        : `Open (${state.lastPinch.pinchRatio})`;
      diagPinchEl.textContent = pinchLabel;
      diagPinchEl.className = state.lastPinch.isPinching ? "good" : "";
      if (quickPinchOut) {
        quickPinchOut.textContent = pinchLabel;
        quickPinchOut.className = state.lastPinch.isPinching ? "good" : "";
      }
    } else if (state.lastGesture?.categoryName) {
      const gLabel = `${state.lastGesture.categoryName} (${
        Math.round((state.lastGesture.score || 0) * 100)
      }%)`;
      diagPinchEl.textContent = gLabel;
      diagPinchEl.className = "";
      if (quickPinchOut) {
        quickPinchOut.textContent = gLabel;
        quickPinchOut.className = "";
      }
    } else {
      diagPinchEl.textContent = "–";
      diagPinchEl.className = "";
      if (quickPinchOut) {
        quickPinchOut.textContent = "–";
        quickPinchOut.className = "";
      }
    }

    if (state.lastPosture?.detected) {
      const tierCls = state.lastPosture.tier === "good"
        ? "good"
        : state.lastPosture.tier === "warn"
        ? "warn"
        : "bad";
      diagNeckEl.textContent = `${state.lastPosture.neckInclinationDeg}°`;
      diagNeckEl.className = tierCls;
      diagTiltEl.textContent = state.lastPosture.shoulderTiltDeg != null
        ? `${state.lastPosture.shoulderTiltDeg}°`
        : "–";
      if (quickNeckOut) {
        quickNeckOut.textContent = `${state.lastPosture.neckInclinationDeg}°`;
        quickNeckOut.className = tierCls;
      }
      if (quickScoreOut) {
        quickScoreOut.textContent = `${state.lastPosture.score}/100`;
        quickScoreOut.className = tierCls;
      }
    } else {
      diagNeckEl.textContent = "–";
      diagNeckEl.className = "";
      diagTiltEl.textContent = "–";
      if (quickNeckOut) {
        quickNeckOut.textContent = "–";
        quickNeckOut.className = "";
      }
      if (quickScoreOut) {
        quickScoreOut.textContent = "–";
        quickScoreOut.className = "";
      }
    }

    const th = state.lastTheremin;
    diagSynthEl.textContent = th
      ? `${th.noteName} · ${Math.round(th.frequencyHz)} Hz${state.audioMuted ? " (muted)" : ""}`
      : "–";
  }

  function renderPosturePanel() {
    const p = state.lastPosture;
    if (!p || !p.detected) {
      postureVerdictCard.dataset.tier = "idle";
      postureVerdictTitle.textContent = state.ready.pose
        ? "No full torso/shoulders detected yet"
        : "Ready for posture tracking";
      postureVerdictCue.textContent = p?.cue ||
        "Click Enable AI & Analyze (~30 MB) above, select Yoga Alignment or Runner Stride, or start Live Webcam.";
      postureNeckOut.textContent = "–";
      postureTiltOut.textContent = "–";
      postureLeanOut.textContent = "–";
      postureScoreOut.textContent = "–";
    } else {
      postureVerdictCard.dataset.tier = p.tier;
      postureVerdictTitle.textContent = p.tier === "good"
        ? `Optimal Alignment (${p.score}/100)`
        : p.tier === "warn"
        ? `Posture Drift (${p.score}/100)`
        : `Slump Alert (${p.score}/100)`;
      postureVerdictCue.textContent = p.cue;
      postureNeckOut.textContent = `${p.neckInclinationDeg}°`;
      postureTiltOut.textContent = p.shoulderTiltDeg != null ? `${p.shoulderTiltDeg}°` : "–";
      postureLeanOut.textContent = p.hipsVisible ? `${p.torsoLeanDeg}°` : "Upper-body";
      postureScoreOut.textContent = `${p.score}/100`;
    }
    syncPipWindow();
  }

  function renderBlendshapesAndGestures() {
    const cats = (state.lastResults.face?.blendshapes?.[0]?.categories || [])
      .filter((c) => c.categoryName !== "_neutral")
      .sort((a, b) => b.score - a.score)
      .slice(0, 8);

    if (!cats.length) {
      blendGridEl.replaceChildren(
        el("p", {
          class: "muted",
          textContent: state.ready.face
            ? "Run on Smile Portrait or webcam to inspect top 8 ARKit blendshapes."
            : "Click Enable AI & Analyze (~30 MB) above to inspect live ARKit expression blendshapes.",
        }),
      );
    } else {
      blendGridEl.replaceChildren(
        ...cats.map((c) => {
          const pct = Math.round((c.score || 0) * 100);
          return el(
            "div",
            { class: "ml-blend-row" },
            el(
              "div",
              { class: "ml-blend-head" },
              el("span", { textContent: c.categoryName }),
              el("strong", { textContent: `${pct}%` }),
            ),
            el(
              "div",
              { class: "ml-blend-track" },
              el("div", { class: "ml-blend-fill", style: `inline-size:${pct}%` }),
            ),
          );
        }),
      );
    }

    const gTop = state.lastGesture;
    const gestureActive = Boolean(gTop?.categoryName && gTop.categoryName !== "None");
    if (gestureBeacon) gestureBeacon.dataset.active = String(gestureActive);
    if (gTop?.categoryName) {
      gestureReadoutEl.textContent = `Gesture: ${gTop.categoryName.replace(/_/g, " ")} (${
        Math.round((gTop.score || 0) * 100)
      }%)`;
    } else {
      gestureReadoutEl.textContent = state.ready.gesture ? "Gesture: None" : "Gesture idle";
    }
  }

  function renderTelemetryTable() {
    if (!state.telemetryLog.length) {
      telemetryBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "5",
            class: "muted",
            textContent:
              "Click Log Posture Snapshot (or pinch Log Posture) to record a session entry.",
          }),
        ),
      );
      return;
    }
    telemetryBody.replaceChildren(
      ...state.telemetryLog.slice(0, 25).map((entry, idx) =>
        el(
          "tr",
          {},
          el("td", { textContent: String(state.telemetryLog.length - idx) }),
          el("td", { textContent: entry.sourcePlate }),
          el("td", {
            textContent: entry.neckInclinationDeg != null ? `${entry.neckInclinationDeg}°` : "–",
          }),
          el("td", { textContent: entry.postureScore != null ? `${entry.postureScore}` : "–" }),
          el("td", { textContent: `${entry.thereminNote} (${entry.thereminHz} Hz)` }),
        )
      ),
    );
  }

  function renderThereminReadouts() {
    const th = state.lastTheremin;
    synthFreqOut.textContent = `${th.frequencyHz} Hz (${th.noteName})`;
    synthCutoffOut.textContent = `${th.cutoffHz} Hz`;
    synthVibOut.textContent = `${th.vibratoDepthHz} Hz @ ${th.vibratoRateHz} Hz`;
    drawThereminScope(synthCanvas, {
      analyser: state.analyser,
      theremin: th,
      muted: state.audioMuted,
    });
  }

  // ── Web Audio Theremin Synth (Strictly Mute-by-Default & User-Initiated) ──

  function ensureAudioGraph() {
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AC) throw new Error("Web Audio API is unavailable in this browser.");
    if (!state.audioCtx) {
      const ctx = new AC();
      const oscMain = ctx.createOscillator();
      const oscSub = ctx.createOscillator();
      const lfoOsc = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      const filterNode = ctx.createBiquadFilter();
      const gainNode = ctx.createGain();
      const analyser = ctx.createAnalyser();

      oscMain.type = synthWaveSelect.value || "triangle";
      oscSub.type = "sine";
      lfoOsc.type = "sine";
      lfoOsc.frequency.value = 5;
      lfoGain.gain.value = 0;

      filterNode.type = "lowpass";
      filterNode.frequency.value = 1200;
      filterNode.Q.value = 1.5;

      gainNode.gain.value = 0;
      analyser.fftSize = 256;

      lfoOsc.connect(lfoGain);
      lfoGain.connect(oscMain.frequency);
      oscMain.connect(filterNode);
      oscSub.connect(filterNode);
      filterNode.connect(gainNode);
      gainNode.connect(analyser);
      analyser.connect(ctx.destination);

      oscMain.start();
      oscSub.start();
      lfoOsc.start();

      state.audioCtx = ctx;
      state.oscMain = oscMain;
      state.oscSub = oscSub;
      state.lfoOsc = lfoOsc;
      state.lfoGain = lfoGain;
      state.filterNode = filterNode;
      state.gainNode = gainNode;
      state.analyser = analyser;
    }
    return state.audioCtx;
  }

  function applyThereminToAudio(th, { forceAudible = false } = {}) {
    if (!state.audioCtx || !state.oscMain || !state.gainNode) return;
    const now = state.audioCtx.currentTime;
    const audible = !state.audioMuted || forceAudible;
    state.oscMain.type = synthWaveSelect.value || "triangle";
    state.oscMain.frequency.setTargetAtTime(th.frequencyHz, now, 0.03);
    state.oscSub.frequency.setTargetAtTime(th.frequencyHz * 0.5, now, 0.03);
    state.oscSub.detune.setTargetAtTime(th.warmthDetuneCents, now, 0.04);
    state.lfoOsc.frequency.setTargetAtTime(th.vibratoRateHz, now, 0.05);
    state.lfoGain.gain.setTargetAtTime(th.vibratoDepthHz, now, 0.04);
    state.filterNode.frequency.setTargetAtTime(th.cutoffHz, now, 0.03);
    state.filterNode.Q.setTargetAtTime(th.resonanceQ, now, 0.04);
    state.gainNode.gain.setTargetAtTime(audible ? th.gain : 0, now, 0.03);
  }

  async function toggleMuteAudio() {
    try {
      if (state.audioMuted) {
        const ctx = ensureAudioGraph();
        if (ctx.state === "suspended") await ctx.resume();
        state.audioMuted = false;
        applyThereminToAudio(state.lastTheremin);
        setStatus("Theremin synth active (Web Audio API).", "ok");
      } else {
        state.audioMuted = true;
        applyThereminToAudio(state.lastTheremin);
        setStatus("Theremin synth muted.");
      }
      syncControls();
      renderDiagnostics();
      renderThereminReadouts();
    } catch (err) {
      setStatus(`Audio init failed: ${String(err?.message || err)}`, "err");
    }
  }

  async function auditionFrameAudio() {
    try {
      if (state.auditionTimer) clearTimeout(state.auditionTimer);
      const ctx = ensureAudioGraph();
      if (ctx.state === "suspended") await ctx.resume();
      applyThereminToAudio(state.lastTheremin, { forceAudible: true });
      const pumpScope = () => {
        if (!state.auditionTimer) return;
        drawThereminScope(synthCanvas, {
          analyser: state.analyser,
          theremin: state.lastTheremin,
          muted: false,
        });
        requestAnimationFrame(pumpScope);
      };
      state.auditionTimer = setTimeout(() => {
        state.auditionTimer = null;
        applyThereminToAudio(state.lastTheremin);
        renderThereminReadouts();
      }, 800);
      requestAnimationFrame(pumpScope);
    } catch (err) {
      setStatus(`Audio audition failed: ${String(err?.message || err)}`, "err");
    }
  }

  function playGentlePostureChime() {
    if (!postureAlertToggle.checked || state.audioMuted) return;
    const nowMs = performance.now();
    if (nowMs - state.lastAlertMs < 4000) return;
    state.lastAlertMs = nowMs;
    try {
      const ctx = ensureAudioGraph();
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = 528;
      g.gain.setValueAtTime(0.001, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.08, ctx.currentTime + 0.04);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.36);
    } catch {
      // Ignore audio chime failure.
    }
  }

  function closeAudioGraph() {
    if (state.auditionTimer) clearTimeout(state.auditionTimer);
    state.auditionTimer = null;
    if (state.audioCtx) {
      try {
        void state.audioCtx.close();
      } catch {
        // Ignore close failure.
      }
      state.audioCtx = null;
      state.oscMain = null;
      state.oscSub = null;
      state.lfoOsc = null;
      state.lfoGain = null;
      state.filterNode = null;
      state.gainNode = null;
      state.analyser = null;
    }
    state.audioMuted = true;
  }

  // ── Document Picture-in-Picture Floating Posture Coach ────────────────────

  function syncPipWindow() {
    const refs = state.pipRefs;
    if (!state.pipWindow || state.pipWindow.closed || !refs) return;
    const p = state.lastPosture;
    refs.score.textContent = p?.detected ? `${p.score}/100` : "–";
    refs.neck.textContent = p?.detected ? `Neck: ${p.neckInclinationDeg}°` : "Neck: –";
    refs.tilt.textContent = p?.shoulderTiltDeg != null ? `Tilt: ${p.shoulderTiltDeg}°` : "Tilt: –";
    refs.cue.textContent = p?.cue || "Ready for pose tracking…";
    refs.card.dataset.tier = p?.tier || "idle";
  }

  function closePipWindow() {
    if (state.pipWindow && !state.pipWindow.closed) {
      try {
        state.pipWindow.close();
      } catch {
        // Ignore close failure.
      }
    }
    state.pipWindow = null;
    state.pipRefs = null;
    syncControls();
  }

  async function togglePipWindow() {
    if (state.pipWindow && !state.pipWindow.closed) {
      closePipWindow();
      setStatus("Floating Posture Coach closed.");
      return;
    }
    const dpi = window.documentPictureInPicture;
    if (!dpi || typeof dpi.requestWindow !== "function") {
      setStatus(
        "Document Picture-in-Picture is unavailable in this browser — using the inline Posture Coach card.",
      );
      return;
    }
    try {
      const pipWin = await dpi.requestWindow({ width: 290, height: 195 });
      const doc = pipWin.document;
      const link = doc.createElement("link");
      link.rel = "stylesheet";
      link.href = new URL("../../public/styles.css", import.meta.url).href;
      const styleLink = doc.createElement("link");
      styleLink.rel = "stylesheet";
      styleLink.href = new URL("./styles.css", import.meta.url).href;
      doc.head.append(link, styleLink);

      doc.body.style.padding = "0.75rem";
      doc.body.style.margin = "0";
      const card = doc.createElement("section");
      card.className = "ml-posture-verdict";
      const title = doc.createElement("strong");
      title.textContent = "Motion Lab Posture Coach";
      const score = doc.createElement("div");
      score.style.fontFamily = "var(--font-mono)";
      score.style.fontSize = "1.35rem";
      score.style.fontWeight = "700";
      const meta = doc.createElement("div");
      meta.style.display = "flex";
      meta.style.gap = "0.75rem";
      meta.style.fontFamily = "var(--font-mono)";
      meta.style.fontSize = "0.78rem";
      const neck = doc.createElement("span");
      const tilt = doc.createElement("span");
      meta.append(neck, tilt);
      const cue = doc.createElement("p");
      card.append(title, score, meta, cue);
      doc.body.append(card);

      state.pipWindow = pipWin;
      state.pipRefs = { card, score, neck, tilt, cue };
      pipWin.addEventListener("pagehide", () => {
        state.pipWindow = null;
        state.pipRefs = null;
        syncControls();
      });
      syncPipWindow();
      syncControls();
      setStatus("Floating Posture Coach PiP window active.", "ok");
    } catch (err) {
      setStatus(`Could not open Document PiP: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Spatial Overlay Hit-Testing & Dwell Targets ────────────────────────────

  function getSpatialTargetRects() {
    // Map DOM targets cleanly into normalized 0..1 coordinates over the spatial stage band
    return [
      {
        id: "airTargetHighlight",
        kind: "button",
        rect: { left: 0.04, top: 0.06, right: 0.34, bottom: 0.34 },
      },
      {
        id: "airTargetSnapshot",
        kind: "button",
        rect: { left: 0.35, top: 0.06, right: 0.65, bottom: 0.34 },
      },
      {
        id: "airTargetMute",
        kind: "button",
        rect: { left: 0.66, top: 0.06, right: 0.96, bottom: 0.34 },
      },
      {
        id: "airFilterSlider",
        kind: "slider",
        rect: { left: 0.04, top: 0.68, right: 0.96, bottom: 0.96 },
      },
    ];
  }

  function applySpatialEvent(ev) {
    if (!ev) return;
    if (ev.type === "pinch-click" || ev.type === "dwell-click") {
      if (ev.targetId === "airTargetHighlight") {
        state.stageHighlight = !state.stageHighlight;
        pushActionLog(`${ev.type}: Stage Highlight ${state.stageHighlight ? "ON" : "OFF"}`);
      } else if (ev.targetId === "airTargetSnapshot") {
        recordTelemetrySnapshot();
        pushActionLog(`${ev.type}: Logged Posture Snapshot`);
      } else if (ev.targetId === "airTargetMute") {
        void toggleMuteAudio();
        pushActionLog(`${ev.type}: Toggled Theremin Audio`);
      }
      syncControls();
    } else if (ev.type === "pinch-scrub" && ev.targetId === "airFilterSlider") {
      const pct = Math.round(ev.value * 100);
      airFilterSlider.value = String(pct);
      airFilterOut.textContent = `${pct}%`;
      pushActionLog(`pinch-scrub: Sensitivity ${pct}%`);
    }
  }

  function updateSpatialOverlayDom(hoveredId, dwellProgress) {
    const targets = [
      [airTargetHighlight, "airTargetHighlight"],
      [airTargetSnapshot, "airTargetSnapshot"],
      [airTargetMute, "airTargetMute"],
      [airSliderWrap, "airFilterSlider"],
    ];
    for (const [elNode, id] of targets) {
      const hovered = hoveredId === id;
      elNode.dataset.hovered = String(hovered);
      if (elNode !== airSliderWrap) {
        elNode.dataset.dwellActive = String(hovered && dwellProgress > 0);
        elNode.style.setProperty("--dwell-pct", String(Math.round(dwellProgress * 100)));
      }
    }
  }

  // ── Telemetry Snapshot & Export Builders ───────────────────────────────────

  function recordTelemetrySnapshot() {
    const p = state.lastPosture;
    const entry = {
      timestampIso: new Date().toISOString(),
      sourcePlate: state.sourceName,
      gesture: state.lastGesture?.categoryName || "None",
      pinchRatio: state.lastPinch?.pinchRatio ?? "",
      neckInclinationDeg: p?.neckInclinationDeg ?? null,
      shoulderTiltDeg: p?.shoulderTiltDeg ?? null,
      torsoLeanDeg: p?.torsoLeanDeg ?? null,
      postureScore: p?.score ?? null,
      postureTier: p?.tier || "insufficient",
      thereminHz: state.lastTheremin?.frequencyHz ?? "",
      thereminNote: state.lastTheremin?.noteName ?? "",
      latencyMs: state.timings.totalMs ?? "",
    };
    state.telemetryLog.unshift(entry);
    if (state.telemetryLog.length > 250) state.telemetryLog.length = 250;
    renderTelemetryTable();
    return entry;
  }

  function buildExport(kind) {
    if (kind === "csv") {
      return {
        filename: "motion-lab-telemetry.csv",
        mime: "text/csv;charset=utf-8",
        content: formatMotionCsv(state.telemetryLog),
      };
    }
    return {
      filename: "motion-lab-telemetry.json",
      mime: "application/json;charset=utf-8",
      content: formatMotionJson({
        sourcePlate: state.sourceName,
        sourceKind: state.sourceKind,
        entries: state.telemetryLog,
        stageInfo: state.stageInfo,
        timings: state.timings,
      }),
    };
  }

  // ── Frame Execution Across All Ready MediaPipe Workers ─────────────────────

  function getActiveSourceElement() {
    if (state.camOn || state.sourceKind === "video") return stageVideo;
    if (state.sourceKind === "procedural") return null;
    return state.imageEl;
  }

  async function processSingleFrame(sourceEl, { mode = "IMAGE", tsMs = performance.now() } = {}) {
    if (!anyStageReady()) return null;
    if (state.sourceKind === "procedural" && !sourceEl) {
      drawCalibrationPlate(stageCanvas);
      return null;
    }
    if (!sourceEl) return null;

    const mySourceSeq = state.sourceSeq;
    const t0 = performance.now();
    const runOrder = [];

    const runStage = async (stageId) => {
      if (!state.ready[stageId]) return null;
      const client = clients[stageId];
      const myDispose = client.disposeSeq;
      const s0 = performance.now();
      const bitmap = await createImageBitmap(sourceEl);
      const res = await client.detectBitmap(bitmap, { mode, tsMs });
      if (myDispose !== client.disposeSeq || mySourceSeq !== state.sourceSeq) return null;
      state.timings[`${stageId}Ms`] = Math.round(performance.now() - s0);
      return res;
    };

    for (const id of ["hand", "face", "pose", "gesture"]) {
      runOrder.push(runStage(id).then((res) => [id, res]));
    }

    const settled = await Promise.allSettled(runOrder);
    if (mySourceSeq !== state.sourceSeq) return null;

    const stageErrors = [];
    for (const item of settled) {
      if (item.status === "fulfilled") {
        const [id, res] = item.value;
        if (res != null) state.lastResults[id] = res;
      } else if (!isDisposedError(item.reason)) {
        const msg = String(item.reason?.message || item.reason);
        stageErrors.push(msg);
      }
    }
    if (stageErrors.length) {
      setStatus(`Inference error: ${stageErrors[0]}`, "err");
    }

    state.timings.totalMs = Math.max(1, Math.round(performance.now() - t0));

    // Prefer HandLandmarker landmarks, falling back to GestureRecognizer landmarks if Hand isn't loaded
    const handLms = state.lastResults.hand?.landmarks?.[0] ||
      state.lastResults.gesture?.landmarks?.[0] ||
      null;
    const mirror = state.camOn && state.mirror;

    const pinch = computePinchMetrics(handLms, {
      pinchThreshold: state.pinchThreshold,
      releaseThreshold: clamp(state.pinchThreshold + 0.14, 0.25, 0.9),
      wasPinching: Boolean(state.lastPinch?.isPinching),
      mirror,
    });
    state.lastPinch = pinch;

    const dwellStep = stepDwellController(state.dwellState, {
      cursor: pinch.cursor,
      isPinching: pinch.isPinching,
      targets: getSpatialTargetRects(),
      nowMs: performance.now(),
      dwellMs: state.dwellMs,
    });
    state.dwellState = dwellStep.state;
    state.dwellProgress = dwellStep.dwellProgress;
    updateSpatialOverlayDom(dwellStep.hoveredId, dwellStep.dwellProgress);
    if (dwellStep.event) applySpatialEvent(dwellStep.event);

    const topGesture = state.lastResults.gesture?.top || null;
    state.lastGesture = topGesture;
    if (topGesture?.categoryName && topGesture.score > 0.72) {
      const mapped = mapGestureAction(topGesture.categoryName);
      const nowMs = performance.now();
      if (mapped && nowMs - state.lastGestureActionMs > 1800) {
        state.lastGestureActionMs = nowMs;
        pushActionLog(`gesture: ${topGesture.categoryName} → ${mapped.label}`);
      }
    }

    const poseLms = state.lastResults.pose?.landmarks?.[0] || null;
    const posture = computePostureMetrics(poseLms);
    state.lastPosture = posture;
    if (posture.detected && posture.tier === "bad") {
      if (!state.badPostureSinceMs) state.badPostureSinceMs = performance.now();
      else if (performance.now() - state.badPostureSinceMs > 2000) playGentlePostureChime();
    } else {
      state.badPostureSinceMs = null;
    }

    const theremin = computeThereminParams({
      handLandmarks: handLms,
      pinch,
      blendshapes: state.lastResults.face?.blendshapes || null,
      scaleMode: synthScaleSelect.value || "pentatonic",
    });
    state.lastTheremin = theremin;
    applyThereminToAudio(theremin);

    if (
      autoLogToggle.checked && posture.detected && performance.now() - state.lastAutoLogMs > 2000
    ) {
      state.lastAutoLogMs = performance.now();
      recordTelemetrySnapshot();
    }

    drawMotionStage(stageCanvas, sourceEl, {
      mirror,
      handResult: state.lastResults.hand || state.lastResults.gesture,
      faceResult: state.lastResults.face,
      poseResult: state.lastResults.pose,
      pinch,
      posture,
      dwellProgress: state.dwellProgress,
      overlays: state.overlays,
      plateKind: state.sourceKind,
    });

    renderDiagnostics();
    renderPosturePanel();
    renderBlendshapesAndGestures();
    renderThereminReadouts();

    return {
      hadErrors: stageErrors.length > 0,
      stageErrors,
      pinch,
      posture,
      gesture: topGesture,
      theremin,
      timings: { ...state.timings },
    };
  }

  async function runActiveFrame() {
    if (state.hasInputError) return null;
    const src = getActiveSourceElement();
    if (state.sourceKind === "procedural") {
      drawCalibrationPlate(stageCanvas);
      setStatus(
        "Procedural 0-person calibration rig active. Pick a photo plate or start webcam to run detectors.",
      );
      return { ok: true, kind: "procedural" };
    }
    if (!src) return null;
    if (!anyStageReady()) {
      setStatus("Click Enable AI & Analyze (~30 MB) above to download and run local tracking.");
      return null;
    }
    setStatus("Running ready MediaPipe detectors off-thread…");
    const res = await processSingleFrame(src, {
      mode: state.sourceKind === "video" || state.camOn ? "VIDEO" : "IMAGE",
      tsMs: performance.now(),
    });
    if (res && !res.hadErrors) {
      setStatus(
        `Processed ${state.sourceName} locally in ${state.timings.totalMs} ms — 0 bytes uploaded.`,
        "ok",
      );
    }
    return res;
  }

  // ── Live Video / Webcam rVFC Loop (Bounded 1-in-Flight) ────────────────────

  function cancelVideoLoop() {
    if (state.rafId == null) return;
    if (state.usingRvfc && stageVideo.cancelVideoFrameCallback) {
      stageVideo.cancelVideoFrameCallback(state.rafId);
    } else {
      cancelAnimationFrame(state.rafId);
    }
    state.rafId = null;
  }

  function scheduleVideoLoop() {
    const onTick = async () => {
      if (!state.camOn && !(state.sourceKind === "video" && state.videoPlaying)) return;
      if (!state.frameInFlight && stageVideo.readyState >= 2) {
        state.frameInFlight = true;
        try {
          if (anyStageReady()) {
            await processSingleFrame(stageVideo, { mode: "VIDEO", tsMs: performance.now() });
          } else {
            drawMotionStage(stageCanvas, stageVideo, {
              mirror: state.camOn && state.mirror,
              overlays: state.overlays,
            });
          }
        } catch (err) {
          if (!isDisposedError(err)) {
            setStatus(`Live frame failed: ${String(err?.message || err)}`, "err");
          }
        } finally {
          state.frameInFlight = false;
        }
      }
      if (state.camOn || (state.sourceKind === "video" && state.videoPlaying)) {
        scheduleVideoLoop();
      }
    };

    if (stageVideo.requestVideoFrameCallback) {
      state.usingRvfc = true;
      state.rafId = stageVideo.requestVideoFrameCallback(onTick);
    } else {
      state.usingRvfc = false;
      state.rafId = requestAnimationFrame(onTick);
    }
  }

  function stopLiveVideoAndCam() {
    state.camOn = false;
    state.videoPlaying = false;
    cancelVideoLoop();
    camGuard.stop();
    if (state.mediaObjectUrl) {
      URL.revokeObjectURL(state.mediaObjectUrl);
      state.mediaObjectUrl = null;
    }
    stageVideo.removeAttribute("src");
    stageVideo.load?.();
  }

  async function toggleWebcam() {
    if (state.camOn) {
      stopLiveVideoAndCam();
      setStatus("Webcam stopped and camera tracks released.");
      await selectPlate(state.plateId);
      return;
    }
    stopLiveVideoAndCam();
    state.sourceSeq += 1;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.plateId = null;
    state.sourceKind = "webcam";
    state.sourceName = "Live Webcam";
    sourceMetaPill.textContent = "WEBCAM · 0 bytes uploaded";
    setStatus("Requesting camera permission…");
    try {
      const res = await camGuard.start(stageVideo);
      if (res.aborted) return;
      state.camOn = true;
      setStatus("Live webcam active — 100% on-device inference.", "ok");
      syncControls();
      scheduleVideoLoop();
    } catch (err) {
      state.camOn = false;
      state.sourceKind = "image";
      setStatus(
        `Camera unavailable or denied (${
          String(err?.message || err)
        }). Bundled sample plates remain ready.`,
        "err",
      );
      syncControls();
      await selectPlate(SAMPLE_PLATES[0].id);
    }
  }

  // ── Sample Plates & Local Image/Video File Ingestion ───────────────────────

  function decodeImageUrl(url) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error(`Failed to decode image: ${url}`));
      im.src = url;
    });
  }

  function clearResultsState() {
    state.lastResults = { hand: null, face: null, pose: null, gesture: null };
    state.lastPinch = null;
    state.lastPosture = null;
    state.lastGesture = null;
    state.timings = { handMs: null, faceMs: null, poseMs: null, gestureMs: null, totalMs: null };
  }

  async function selectPlate(plateId) {
    const plate = getSamplePlateById(plateId) || SAMPLE_PLATES[0];
    stopLiveVideoAndCam();
    const mySeq = ++state.sourceSeq;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.plateId = plate.id;
    state.sourceName = plate.label;
    clearResultsState();

    if (plate.kind === "procedural") {
      state.sourceKind = "procedural";
      state.imageEl = null;
      sourceMetaPill.textContent = "PROCEDURAL · 0-person plate";
      drawCalibrationPlate(stageCanvas);
      renderDiagnostics();
      renderPosturePanel();
      renderBlendshapesAndGestures();
      renderThereminReadouts();
      syncControls();
      setStatus("Calibration rig active. Pick a sample photo or upload media to run inference.");
      return { ok: true, plateId: plate.id };
    }

    try {
      const im = await decodeImageUrl(plate.src);
      if (mySeq !== state.sourceSeq) return { ok: false, stale: true };
      state.sourceKind = "image";
      state.imageEl = im;
      sourceMetaPill.textContent =
        `IMAGE · ${im.naturalWidth}×${im.naturalHeight} · 0 bytes uploaded`;
      drawMotionStage(stageCanvas, im, { overlays: state.overlays });
      renderDiagnostics();
      renderPosturePanel();
      renderBlendshapesAndGestures();
      renderThereminReadouts();
      syncControls();
      if (anyStageReady() && !state.packing) {
        await runActiveFrame();
      } else {
        setStatus(
          `${plate.label} ready (${im.naturalWidth}×${im.naturalHeight}). Click Enable AI & Analyze (~30 MB) above to detect landmarks.`,
        );
      }
      return { ok: true, plateId: plate.id };
    } catch (err) {
      if (mySeq !== state.sourceSeq) return { ok: false, stale: true };
      state.hasInputError = true;
      state.inputErrorMsg = String(err?.message || err);
      setStatus(state.inputErrorMsg, "err");
      syncControls();
      return { ok: false, error: state.inputErrorMsg };
    }
  }

  async function handleIncomingFile(file) {
    const check = validateMediaFile(file);
    if (!check.ok) {
      state.hasInputError = true;
      state.inputErrorMsg = check.error;
      setStatus(check.error, "err");
      syncControls();
      return;
    }

    stopLiveVideoAndCam();
    const mySeq = ++state.sourceSeq;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.plateId = null;
    state.sourceName = check.name;
    clearResultsState();

    const objUrl = URL.createObjectURL(file);
    state.mediaObjectUrl = objUrl;

    if (check.kind === "image") {
      try {
        const im = await decodeImageUrl(objUrl);
        if (mySeq !== state.sourceSeq) return;
        state.sourceKind = "image";
        state.imageEl = im;
        sourceMetaPill.textContent =
          `UPLOAD IMAGE · ${im.naturalWidth}×${im.naturalHeight} · 0 bytes uploaded`;
        drawMotionStage(stageCanvas, im, { overlays: state.overlays });
        syncControls();
        if (anyStageReady()) await runActiveFrame();
        else setStatus(`Loaded image "${check.name}" locally.`, "ok");
      } catch (err) {
        if (mySeq !== state.sourceSeq) return;
        state.hasInputError = true;
        state.inputErrorMsg = `Could not decode image "${check.name}": ${
          String(err?.message || err)
        }`;
        setStatus(state.inputErrorMsg, "err");
        syncControls();
      }
      return;
    }

    // Local video ingestion
    state.sourceKind = "video";
    state.imageEl = null;
    stageVideo.src = objUrl;
    stageVideo.onloadeddata = async () => {
      if (mySeq !== state.sourceSeq) return;
      videoMetaEl.textContent = `${stageVideo.videoWidth}×${stageVideo.videoHeight} · ${
        stageVideo.duration ? stageVideo.duration.toFixed(1) + "s" : ""
      }`;
      sourceMetaPill.textContent =
        `UPLOAD VIDEO · ${stageVideo.videoWidth}×${stageVideo.videoHeight} · 0 bytes uploaded`;
      drawMotionStage(stageCanvas, stageVideo, { overlays: state.overlays });
      syncControls();
      if (anyStageReady()) await runActiveFrame();
      else setStatus(`Loaded video "${check.name}" locally. Click Play Video or Step Frame.`, "ok");
    };
    stageVideo.onerror = () => {
      if (mySeq !== state.sourceSeq) return;
      state.hasInputError = true;
      state.inputErrorMsg = `Could not decode video "${check.name}".`;
      setStatus(state.inputErrorMsg, "err");
      syncControls();
    };
  }

  // ── Shared Model Loader + Model Pack Bar Wiring ────────────────────────────

  function scheduleAutoFrame() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (state.packing || state.hasInputError || state.camOn || !anyStageReady()) return;
      if (state.sourceKind === "image" && state.imageEl) {
        void runActiveFrame();
      }
    }, 60);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (!state.packing && !state.hasInputError) scheduleAutoFrame();
  }

  function formatRemainingMessage(releasedId) {
    const remaining = Object.keys(STAGE_LABELS)
      .filter((id) => {
        if (id === releasedId) return false;
        const snap = loaders[id]?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map((id) => STAGE_LABELS[id]);
    if (!remaining.length) {
      return "All MediaPipe models released from memory. Weights stay cached on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(", ")
    } remain ready.`;
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    state.lastResults[stageId] = null;
    if (!state.hasInputError) setStatus(formatRemainingMessage(stageId));
    syncControls();
    renderDiagnostics();
    renderPosturePanel();
    renderBlendshapesAndGestures();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    syncControls();
    setStatus(`${STAGE_LABELS[stageId]} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.hand = createModelLoader({
    mount: $("loader-hand"),
    group: false,
    label: "Stage 1 · Hand Landmarker (8 MB)",
    model: {
      modelId:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      runtime: "mediapipe",
      sizeMB: STAGE_HAND_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.hand.load(onProgress),
    onReady: (info) => onStageReady("hand", info),
    onError: (err) => onStageError("hand", err),
    dispose: () => clients.hand.dispose("Hand Landmarker released from memory"),
    onDispose: () => onStageDispose("hand"),
  });

  loaders.face = createModelLoader({
    mount: $("loader-face"),
    group: false,
    label: "Stage 2 · Face Landmarker (4 MB)",
    model: {
      modelId:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      runtime: "mediapipe",
      sizeMB: STAGE_FACE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.face.load(onProgress),
    onReady: (info) => onStageReady("face", info),
    onError: (err) => onStageError("face", err),
    dispose: () => clients.face.dispose("Face Landmarker released from memory"),
    onDispose: () => onStageDispose("face"),
  });

  loaders.pose = createModelLoader({
    mount: $("loader-pose"),
    group: false,
    label: "Stage 3 · Pose Landmarker (10 MB)",
    model: {
      modelId:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      runtime: "mediapipe",
      sizeMB: STAGE_POSE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.pose.load(onProgress),
    onReady: (info) => onStageReady("pose", info),
    onError: (err) => onStageError("pose", err),
    dispose: () => clients.pose.dispose("Pose Landmarker released from memory"),
    onDispose: () => onStageDispose("pose"),
  });

  loaders.gesture = createModelLoader({
    mount: $("loader-gesture"),
    group: false,
    label: "Stage 4 · Gesture Recognizer (8 MB)",
    model: {
      modelId:
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
      runtime: "mediapipe",
      sizeMB: STAGE_GESTURE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.gesture.load(onProgress),
    onReady: (info) => onStageReady("gesture", info),
    onError: (err) => onStageError("gesture", err),
    dispose: () => clients.gesture.dispose("Gesture Recognizer released from memory"),
    onDispose: () => onStageDispose("gesture"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [loaders.hand, loaders.face, loaders.pose, loaders.gesture],
      title: "Local Motion Engine (~30 MB · MediaPipe Tasks)",
      description:
        "Hand (21 pts), Face (478 pts + 52 blendshapes), Pose (33 pts), and Gesture detectors running privately off the main thread.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      state.packSnap = packSnap;
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) {
          packTeardownSeen = true;
          setInlineProgress(null);
        } else {
          const pct = computePackProgressPct(packSnap);
          setInlineProgress(pct != null && pct > 0 ? pct : "indeterminate");
          setStatus(
            packSnap.statusText ||
              (pct != null && pct > 0
                ? `Loading local MediaPipe models (${pct}%)…`
                : "Initialising local MediaPipe workers…"),
          );
        }
      }
      state.packing = isBusy;
      if (wasPacking && !state.packing) {
        setInlineProgress(null);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        state.pendingAnalyze = false;
        if (wasTeardown) {
          syncControls();
          return;
        }
        if (packSnap.state === "partial-error" && !anyStageReady()) {
          setStatus(
            "Model download or initialisation failed. Click Retry AI & Analyze above.",
            "err",
          );
          syncControls();
          return;
        }
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.camOn) return;
          if (anyStageReady()) void runActiveFrame();
        });
      }
      syncControls();
    });
  }

  async function ensurePackAndAnalyze() {
    if (state.hasInputError) return null;
    if (anyStageReady() && !state.packing) {
      if (state.camOn) {
        setStatus("Live webcam tracking active — 100% on-device inference.", "ok");
        return { ok: true, live: true };
      }
      return await runActiveFrame();
    }
    if (!packBar || typeof packBar.triggerPrimaryAction !== "function") {
      setStatus("Load the tracking models in Engine & Local Models below to analyze this frame.");
      return null;
    }

    const snap = await waitUntilSettled(packBar);
    if (anyStageReady() && !state.packing) {
      return state.camOn ? { ok: true, live: true } : await runActiveFrame();
    }
    if (snap?.state === "unsupported" && !snap?.primaryAction) {
      setStatus("Local MediaPipe models are unsupported on this device.", "err");
      return null;
    }

    state.pendingAnalyze = !state.camOn;
    setInlineProgress("indeterminate");
    const cachedOnly = Boolean(
      snap && (snap.primaryAction?.kind === "load" ||
        (snap.downloadCount === 0 && snap.releasedCount > 0)),
    );
    setStatus(
      cachedOnly
        ? "Reloading cached MediaPipe models (~0 B download)…"
        : "Downloading local MediaPipe models (~30 MB)…",
    );
    syncControls();

    try {
      await Promise.resolve().then(() => packBar.triggerPrimaryAction());
    } catch (err) {
      state.pendingAnalyze = false;
      setInlineProgress(null);
      setStatus(`Model load failed: ${String(err?.message || err)}`, "err");
      syncControls();
      return null;
    }

    if (anyStageReady() && !state.packing && state.pendingAnalyze && !state.camOn) {
      state.pendingAnalyze = false;
      setInlineProgress(null);
      return await runActiveFrame();
    }
    return null;
  }

  // ── Sample Strip & UI Event Wiring ─────────────────────────────────────────

  sampleStripEl.replaceChildren(
    ...SAMPLE_PLATES.map((plate) => {
      const thumbEl = plate.kind === "image"
        ? el("img", {
          class: "sample-thumb",
          src: plate.src,
          alt: plate.alt,
          crossorigin: "anonymous",
          width: "48",
          height: "38",
        })
        : el("span", { class: "sample-thumb-rig", "aria-hidden": "true", textContent: "RIG" });
      const btn = el(
        "button",
        {
          type: "button",
          class: "sample-thumb-btn",
          "data-plate-id": plate.id,
          "aria-pressed": String(plate.id === state.plateId),
        },
        thumbEl,
        el(
          "span",
          { class: "sample-thumb-meta" },
          el("strong", { textContent: plate.label }),
          el("span", { textContent: plate.badge }),
        ),
      );
      btn.addEventListener("click", () => {
        void selectPlate(plate.id);
      });
      return btn;
    }),
  );
  renderSampleCredits();

  webcamBtn.addEventListener("click", () => {
    void toggleWebcam();
  });
  runAllBtn.addEventListener("click", () => {
    void ensurePackAndAnalyze();
  });

  videoPlayBtn.addEventListener("click", async () => {
    if (state.sourceKind !== "video") return;
    if (state.videoPlaying) {
      state.videoPlaying = false;
      stageVideo.pause();
      cancelVideoLoop();
    } else {
      try {
        await stageVideo.play();
        state.videoPlaying = true;
        scheduleVideoLoop();
      } catch (err) {
        setStatus(`Video playback failed: ${String(err?.message || err)}`, "err");
      }
    }
    syncControls();
  });

  videoStepBtn.addEventListener("click", () => {
    if (state.sourceKind !== "video") return;
    state.videoPlaying = false;
    stageVideo.pause();
    cancelVideoLoop();
    const dur = stageVideo.duration || 10;
    stageVideo.currentTime = Math.min(dur, stageVideo.currentTime + 0.1);
    stageVideo.onseeked = () => {
      stageVideo.onseeked = null;
      void runActiveFrame();
    };
    syncControls();
  });

  airTargetHighlight.addEventListener(
    "click",
    () => applySpatialEvent({ type: "pinch-click", targetId: "airTargetHighlight" }),
  );
  airTargetSnapshot.addEventListener(
    "click",
    () => applySpatialEvent({ type: "pinch-click", targetId: "airTargetSnapshot" }),
  );
  airTargetMute.addEventListener(
    "click",
    () => applySpatialEvent({ type: "pinch-click", targetId: "airTargetMute" }),
  );
  airFilterSlider.addEventListener("input", () => {
    airFilterOut.textContent = `${airFilterSlider.value}%`;
  });

  for (
    const [chk, key] of [
      [toggleOverlaySkel, "skeleton"],
      [toggleOverlayPosture, "posture"],
      [toggleOverlayPinch, "pinch"],
      [toggleOverlayHud, "hud"],
    ]
  ) {
    chk.checked = state.overlays[key];
    chk.addEventListener("change", () => {
      state.overlays[key] = Boolean(chk.checked);
      const src = getActiveSourceElement();
      drawMotionStage(stageCanvas, src, {
        mirror: state.camOn && state.mirror,
        handResult: state.lastResults.hand || state.lastResults.gesture,
        faceResult: state.lastResults.face,
        poseResult: state.lastResults.pose,
        pinch: state.lastPinch,
        posture: state.lastPosture,
        dwellProgress: state.dwellProgress,
        overlays: state.overlays,
        plateKind: state.sourceKind,
      });
    });
  }

  tabAirBtn.addEventListener("click", () => selectTab("air-pinch"));
  tabPostureBtn.addEventListener("click", () => selectTab("posture"));
  tabThereminBtn.addEventListener("click", () => selectTab("theremin"));

  pinchThresholdInput.addEventListener("input", () => {
    state.pinchThreshold = Number(pinchThresholdInput.value);
    pinchThresholdOut.textContent = state.pinchThreshold.toFixed(2);
  });
  dwellMsInput.addEventListener("input", () => {
    state.dwellMs = Number(dwellMsInput.value);
    dwellMsOut.textContent = `${state.dwellMs} ms`;
  });
  mirrorCamToggle.addEventListener("change", () => {
    state.mirror = Boolean(mirrorCamToggle.checked);
  });

  pipToggleBtn.addEventListener("click", () => {
    void togglePipWindow();
  });
  logSnapshotBtn.addEventListener("click", () => {
    recordTelemetrySnapshot();
    setStatus("Recorded local posture & kinematics snapshot.", "ok");
  });
  exportCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  synthMuteBtn.addEventListener("click", () => {
    void toggleMuteAudio();
  });
  synthAuditionBtn.addEventListener("click", () => {
    void auditionFrameAudio();
  });
  synthScaleSelect.addEventListener("change", () => {
    state.lastTheremin = computeThereminParams({
      handLandmarks: state.lastResults.hand?.landmarks?.[0] ||
        state.lastResults.gesture?.landmarks?.[0] || null,
      pinch: state.lastPinch,
      blendshapes: state.lastResults.face?.blendshapes || null,
      scaleMode: synthScaleSelect.value,
    });
    applyThereminToAudio(state.lastTheremin);
    renderThereminReadouts();
    renderDiagnostics();
  });
  synthWaveSelect.addEventListener("change", () => {
    applyThereminToAudio(state.lastTheremin);
  });

  // File input + Drag-drop (WITHOUT stopPropagation) + Capture cleanup + Paste checking defaultPrevented
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  mediaFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = mediaFileInput.files?.[0];
    mediaFileInput.value = "";
    if (file) void handleIncomingFile(file);
  });

  window.addEventListener("dragenter", (e) => {
    if (!hasFileTransfer(e)) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFileTransfer(e)) return;
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) delete workspaceFrame.dataset.dropHover;
  });
  window.addEventListener("dragend", clearDropHover, { capture: true });
  window.addEventListener("drop", clearDropHover, { capture: true });
  window.addEventListener("drop", (e) => {
    clearDropHover();
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    void handleIncomingFile(files[0]);
  });

  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      void handleIncomingFile(files[0]);
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleIncomingFile(file);
      } catch (err) {
        setStatus(`Could not open launched media file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  const webMcp = registerMotionLabWebMcpTools({
    getSnapshot: () => ({
      sourceName: state.sourceName,
      sourceKind: state.sourceKind,
      ready: { ...state.ready },
      pinch: state.lastPinch,
      posture: state.lastPosture,
      gesture: state.lastGesture,
      theremin: state.lastTheremin,
      telemetryCount: state.telemetryLog.length,
    }),
    selectPlate: (id) => selectPlate(id),
    runActiveFrame: () => runActiveFrame(),
    buildExport: (kind) => buildExport(kind),
  });

  window.addEventListener("pagehide", () => {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    stopLiveVideoAndCam();
    camGuard.destroy();
    closeAudioGraph();
    closePipWindow();
    webMcp.cleanup();
    void clients.hand.dispose("Page unloading");
    void clients.face.dispose("Page unloading");
    void clients.pose.dispose("Page unloading");
    void clients.gesture.dispose("Page unloading");
    revokePendingDownloads();
  });

  renderActionLog();
  renderTelemetryTable();
  renderThereminReadouts();
  selectTab("air-pinch");
  void selectPlate(SAMPLE_PLATES[0].id);

  return {
    state,
    clients,
    loaders,
    packBar,
    camGuard,
    selectPlate,
    handleIncomingFile,
    runActiveFrame,
    buildExport,
    spatialOverlay,
  };
}
