// Video Narrator Studio Controller (/showcases/video-narrator/, standalone PWA: narrator.webai.show)
// Chains 3 audited browser-native AI workers strictly off the main thread:
//   Stage 1 · Meta DINOv3 ViT-S/16 Shot-Cut Detector: ../../models/dinov3-vits16/worker.js
//   Stage 2 · ViT-GPT2 Scene & Alt-Text Captioner:    ../../models/vit-gpt2-captioning/worker.js
//   Stage 3 · KittenTTS Nano 0.8 Audio Narrator:      ../../models/kitten-tts-nano-0-8/worker.js
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, createCamGuard, clearInputError, and registerVideoNarratorWebMcpTools cleanly.

import {
  CAPTION_DTYPE,
  CAPTION_RUNTIME,
  CAPTION_SIZE_MB,
  clampNumber,
  computeDuckingGain,
  computeKenBurnsFrameRect,
  computeSampleTimestamps,
  computeTimelineGeometry,
  DEFAULT_CUT_THRESHOLD,
  DEFAULT_SAMPLE_INTERVAL_SEC,
  detectShotBoundaries,
  DINO_INPUT_EDGE,
  DINOV3_DTYPE,
  DINOV3_RUNTIME,
  DINOV3_SIZE_MB,
  encodeWav16BitMono,
  flattenRgbaToWhiteRgb,
  formatAltTextMarkdown,
  formatClockSec,
  formatSessionJson,
  formatStoryboardCsv,
  formatVttTimestamp,
  formatWebVtt,
  KITTEN_VOICES,
  MAX_CUT_THRESHOLD,
  MAX_SAMPLE_FRAMES,
  MAX_UPLOAD_BYTES,
  MIN_CUT_THRESHOLD,
  SAMPLE_REELS,
  stitchAudioDescriptionTrack,
  THUMB_HEIGHT,
  THUMB_WIDTH,
  TOTAL_PACK_SIZE_MB,
  TTS_DTYPE,
  TTS_RUNTIME,
  TTS_SAMPLE_RATE,
  TTS_SIZE_MB,
} from "./narrator-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/dinov3-vits16/worker.js", import.meta.url),
  stage2: new URL("../../models/vit-gpt2-captioning/worker.js", import.meta.url),
  stage3: new URL("../../models/kitten-tts-nano-0-8/worker.js", import.meta.url),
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

export function clearInputError(state) {
  if (!state || typeof state !== "object") return state;
  state.hasInputError = false;
  state.inputErrorMsg = null;
  state.readingFile = false;
  return state;
}

// ── Lifecycle-Safe FIFO Stage Worker Client (with token streaming support) ───

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = false,
    loadPayload = { type: "load" },
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);
    this._loadPayload = loadPayload;

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this._loadId = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this._inFlight = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || !this.ready || job.worker !== this.worker) {
        job.reject(makeDisposedError(`${this.label} was released before job started`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length > 0) {
          job.worker.postMessage(job.payload, job.transfer);
        } else {
          job.worker.postMessage(job.payload);
        }
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "token") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onToken?.(msg);
      }
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg, device: msg.device || "wasm" };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.readyInfo);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._loading = false;
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        const loadId = ++this._loadId;
        try {
          worker.postMessage({ ...this._loadPayload, loadId });
        } catch (err) {
          this._loading = false;
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  request(type, data = {}, { transfer = [], onToken = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not ready`));
    }
    const id = ++this._id;
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        worker,
        payload: { ...data, type, id },
        transfer,
        onToken,
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "Released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
    return true;
  }
}

// ── Race-Free User-Initiated Webcam Clip Guard (createCamGuard) ──────────────

function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop?.();
    } catch {
      // Ignore already-stopped tracks.
    }
  }
}

function pickVideoRecorderMime(RecorderCtor) {
  if (!RecorderCtor || typeof RecorderCtor.isTypeSupported !== "function") return undefined;
  for (
    const mime of [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4",
    ]
  ) {
    try {
      if (RecorderCtor.isTypeSupported(mime)) return mime;
    } catch {
      // Try next candidate.
    }
  }
  return undefined;
}

export function createCamGuard({
  win = typeof window !== "undefined" ? window : null,
  getUserMedia = null,
  MediaRecorderCtor = null,
  maxDurationSec = 6,
} = {}) {
  const resolveGUM = getUserMedia ||
    ((constraints) => {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        return Promise.reject(
          new Error("Webcam recording requires a secure context with getUserMedia."),
        );
      }
      return navigator.mediaDevices.getUserMedia(constraints);
    });
  const RecorderCtor = MediaRecorderCtor ??
    (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);

  let startGen = 0;
  let starting = false;
  let recording = false;
  let unloaded = false;
  let stream = null;
  let recorder = null;
  let boundVideo = null;
  let autoStopTimer = null;
  let countdownTimer = null;
  let boundPagehide = false;
  let burstTimer = null;
  let burstFrames = [];
  let burstCallback = null;

  const clearTimers = () => {
    if (autoStopTimer) {
      clearTimeout(autoStopTimer);
      autoStopTimer = null;
    }
    if (countdownTimer) {
      clearInterval(countdownTimer);
      countdownTimer = null;
    }
    if (burstTimer) {
      clearInterval(burstTimer);
      burstTimer = null;
    }
  };

  const detachVideo = () => {
    if (!boundVideo) return;
    try {
      boundVideo.pause?.();
    } catch {
      // Ignore pause errors.
    }
    boundVideo.srcObject = null;
    boundVideo = null;
  };

  const cleanupHardware = () => {
    clearTimers();
    detachVideo();
    if (stream) {
      stopStreamTracks(stream);
      stream = null;
    }
    recorder = null;
  };

  const abort = ({ unloaded: isUnload = false } = {}) => {
    if (isUnload) unloaded = true;
    startGen += 1;
    starting = false;
    recording = false;
    burstCallback = null;
    burstFrames = [];
    const activeRec = recorder;
    recorder = null;
    if (activeRec && activeRec.state && activeRec.state !== "inactive") {
      try {
        activeRec.stop();
      } catch {
        // Ignore recorder stop errors during abort.
      }
    }
    cleanupHardware();
  };

  const onPageHide = () => abort({ unloaded: true });
  const ensurePagehide = () => {
    if (boundPagehide || !win || typeof win.addEventListener !== "function") return;
    boundPagehide = true;
    win.addEventListener("pagehide", onPageHide);
  };

  return {
    get recording() {
      return recording;
    },
    get starting() {
      return starting;
    },
    get active() {
      return recording || starting;
    },
    get isActive() {
      return recording || starting || stream !== null;
    },
    isSupported() {
      return Boolean(
        getUserMedia ||
          (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia),
      );
    },
    async start({
      videoEl = null,
      durationSec = maxDurationSec,
      onTick = null,
      onComplete = null,
      onFrameBurst = null,
      onStateChange = null,
    } = {}) {
      if (starting || recording || unloaded) {
        return { started: false, aborted: false };
      }
      ensurePagehide();
      const myGen = ++startGen;
      const boundSec = clampNumber(durationSec, 4, 10, 6);
      starting = true;
      onStateChange?.();

      let nextStream;
      try {
        nextStream = await resolveGUM({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 360 } },
          audio: false,
        });
      } catch (err) {
        if (myGen === startGen) {
          starting = false;
          onStateChange?.();
        }
        throw err;
      }

      if (myGen !== startGen || unloaded) {
        stopStreamTracks(nextStream);
        return { started: false, aborted: true };
      }

      stream = nextStream;
      boundVideo = videoEl || null;
      if (boundVideo) {
        boundVideo.srcObject = nextStream;
        boundVideo.muted = true;
        try {
          await boundVideo.play?.();
        } catch (err) {
          cleanupHardware();
          if (myGen === startGen) {
            starting = false;
            onStateChange?.();
          }
          throw err;
        }
        if (myGen !== startGen || unloaded) {
          cleanupHardware();
          return { started: false, aborted: true };
        }
      }

      const startAt = Date.now();
      const emitTick = () => {
        const remain = Math.max(0, boundSec - (Date.now() - startAt) / 1000);
        onTick?.(remain, boundSec);
      };
      emitTick();
      countdownTimer = setInterval(emitTick, 200);

      // Prefer MediaRecorder for a real video clip; fall back to frame-burst capture if unsupported.
      let usedMediaRecorder = false;
      if (typeof RecorderCtor === "function") {
        const mime = pickVideoRecorderMime(RecorderCtor);
        const chunks = [];
        try {
          const rec = mime
            ? new RecorderCtor(nextStream, { mimeType: mime })
            : new RecorderCtor(nextStream);
          recorder = rec;
          rec.addEventListener("dataavailable", (e) => {
            if (e?.data && e.data.size > 0) chunks.push(e.data);
          });
          rec.addEventListener("stop", () => {
            if (myGen !== startGen || unloaded) {
              cleanupHardware();
              return;
            }
            const usedMime = rec.mimeType || mime || "video/webm";
            recording = false;
            starting = false;
            cleanupHardware();
            onStateChange?.();
            const blob = new Blob(chunks, { type: usedMime });
            onComplete?.(blob, usedMime);
          });
          rec.start(250);
          usedMediaRecorder = true;
        } catch {
          recorder = null;
          usedMediaRecorder = false;
        }
      }

      starting = false;
      recording = true;
      onStateChange?.();

      if (!usedMediaRecorder && boundVideo && typeof document !== "undefined") {
        burstFrames = [];
        const scratch = document.createElement("canvas");
        scratch.width = 480;
        scratch.height = 270;
        const sctx = scratch.getContext("2d");
        const snapFrame = () => {
          if (!recording || !boundVideo || !sctx) return;
          const tSec = Math.round(((Date.now() - startAt) / 1000) * 100) / 100;
          sctx.drawImage(boundVideo, 0, 0, scratch.width, scratch.height);
          burstFrames.push({
            timeSec: tSec,
            dataUrl: scratch.toDataURL("image/jpeg", 0.86),
          });
        };
        snapFrame();
        burstTimer = setInterval(snapFrame, 800);
        burstCallback = () => {
          const captured = [...burstFrames];
          burstFrames = [];
          const dur = Math.max(1, (Date.now() - startAt) / 1000);
          onFrameBurst?.(captured, dur);
        };
      }

      autoStopTimer = setTimeout(() => {
        if (myGen === startGen && recording) {
          this.stop();
        }
      }, boundSec * 1000);

      return { started: true, aborted: false, mode: usedMediaRecorder ? "recorder" : "burst" };
    },
    stop() {
      if (!recording && !starting) return false;
      if (starting && !recording) {
        abort();
        return true;
      }
      clearTimers();
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
          return true;
        } catch {
          // Fall through to hard cleanup.
        }
      }
      const finishBurst = burstCallback;
      burstCallback = null;
      recording = false;
      starting = false;
      cleanupHardware();
      finishBurst?.();
      return true;
    },
    abort,
    destroy() {
      abort({ unloaded: true });
      if (boundPagehide && win && typeof win.removeEventListener === "function") {
        win.removeEventListener("pagehide", onPageHide);
        boundPagehide = false;
      }
    },
  };
}

// ── WebMCP Registration (2-arg registerTool(def, { signal }) + AbortController) ─

export function registerVideoNarratorWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext || doc?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], controller: null, cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;

  const toolDefs = [
    {
      name: "list_keyframes",
      description:
        "List detected DINOv3 shot-cut keyframes with timestamps, inter-shot cosine similarity scores, editable ViT-GPT2 audio descriptions, and KittenTTS audio durations.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.listKeyframes(),
    },
    {
      name: "export_webvtt",
      description:
        "Export the current edited Video Narrator audio-description cues as a standards-compliant WebVTT (<track kind='descriptions'>) string.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.exportWebVtt(),
    },
    {
      name: "set_cut_threshold",
      description:
        "Adjust the DINOv3 consecutive-frame cosine similarity cut threshold (0.40 to 0.95) and recompute shot boundaries from cached frame embeddings.",
      inputSchema: {
        type: "object",
        properties: {
          threshold: {
            type: "number",
            minimum: MIN_CUT_THRESHOLD,
            maximum: MAX_CUT_THRESHOLD,
            description: "Cosine similarity cut threshold between 0.40 and 0.95.",
          },
        },
        required: ["threshold"],
      },
      execute: async ({ threshold } = {}) => api.setCutThreshold(threshold),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration or partial UA support.
    }
  }

  return {
    registered,
    controller: ac,
    cleanup() {
      ac.abort();
      if (typeof mc.unregisterTool === "function") {
        for (const name of registered) {
          try {
            mc.unregisterTool(name);
          } catch {
            // Already removed by signal abort.
          }
        }
      }
    },
  };
}

// ── DOM & Styling Helpers (zero innerHTML, zero raw hex) ─────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "value") node.value = String(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-raised", "rgb(255 255 255)"),
    bgSec: pick("--bg-secondary", "rgb(242 239 232)"),
    color: pick("--color", "rgb(25 24 22)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    border: pick("--border", "rgb(226 221 211)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
  };
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.addEventListener("load", () => resolve(img), { once: true });
    img.addEventListener(
      "error",
      () => reject(new Error(`Could not decode media plate: ${url}`)),
      { once: true },
    );
    img.src = url;
  });
}

function seekVideoElement(video, targetSec, timeoutMs = 4500) {
  return new Promise((resolve, reject) => {
    const clamped = clampNumber(
      targetSec,
      0,
      Math.max(0, (Number(video.duration) || 0) - 0.04),
      0,
    );
    let settled = false;
    const finish = (err = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onErr);
      if (err) reject(err);
      else resolve();
    };
    const onSeeked = () => {
      if (typeof video.requestVideoFrameCallback === "function") {
        let rvfcDone = false;
        const rvfcTimer = setTimeout(() => {
          if (!rvfcDone) {
            rvfcDone = true;
            finish();
          }
        }, 180);
        video.requestVideoFrameCallback(() => {
          if (!rvfcDone) {
            rvfcDone = true;
            clearTimeout(rvfcTimer);
            finish();
          }
        });
      } else {
        finish();
      }
    };
    const onErr = () => finish(new Error("Video seek failed while extracting frames."));
    const timer = setTimeout(() => finish(), timeoutMs);

    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onErr, { once: true });

    if (Math.abs((video.currentTime || 0) - clamped) < 0.008 && video.readyState >= 2) {
      finish();
      return;
    }
    try {
      video.currentTime = clamped;
    } catch (err) {
      finish(err instanceof Error ? err : new Error(String(err)));
    }
  });
}

function waitForVideoMetadata(video, timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    if (video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0) {
      resolve();
      return;
    }
    let settled = false;
    const done = (err = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      video.removeEventListener("loadeddata", onOk);
      video.removeEventListener("loadedmetadata", onMeta);
      video.removeEventListener("error", onErr);
      if (err) reject(err);
      else resolve();
    };
    const onMeta = () => {
      if (Number.isFinite(video.duration) && video.duration > 0) done();
    };
    const onOk = () => done();
    const onErr = () =>
      done(new Error("Could not decode that video file. Try an MP4 or WebM clip."));
    const timer = setTimeout(() => done(new Error("Timed out loading video metadata.")), timeoutMs);
    video.addEventListener("loadedmetadata", onMeta);
    video.addEventListener("loadeddata", onOk);
    video.addEventListener("error", onErr);
  });
}

// ── Main Studio Bootstrap ────────────────────────────────────────────────────

export function initVideoNarrator({ createModelLoader, createModelPack, initStudioBar }) {
  const $ = (id) => document.getElementById(id);

  if (
    typeof globalThis.location !== "undefined" &&
    new URLSearchParams(globalThis.location.search).get("standalone") === "1"
  ) {
    document.documentElement.dataset.hostMode = "standalone";
  }

  initStudioBar?.();

  const workspaceFrame = $("workspaceFrame");
  const sampleRow = $("sampleRow");
  const creditText = $("creditText");
  const intervalSelect = $("intervalSelect");
  const camBtn = $("camBtn");
  const videoFileInput = $("videoFileInput");
  const statusEl = $("narratorStatus");
  const sourceMetaPill = $("sourceMetaPill");
  const batchProgress = $("batchProgress");

  const diagFrames = $("diagFrames");
  const diagShots = $("diagShots");
  const diagMinCos = $("diagMinCos");
  const diagNarrated = $("diagNarrated");
  const diagLatency = $("diagLatency");

  const runPipelineBtn = $("runPipelineBtn");
  const detectShotsBtn = $("detectShotsBtn");
  const captionAllBtn = $("captionAllBtn");
  const narrateAllBtn = $("narrateAllBtn");

  const reelCanvas = $("reelCanvas");
  const stageVideo = $("stageVideo");
  const adTrack = $("adTrack");
  const camBadge = $("camBadge");
  const adBar = $("adBar");
  const adShotBadge = $("adShotBadge");
  const adCaptionText = $("adCaptionText");

  const timelineCanvas = $("timelineCanvas");
  const playBtn = $("playBtn");
  const stopBtn = $("stopBtn");
  const narrateToggle = $("narrateToggle");
  const ambientToggle = $("ambientToggle");
  const playheadPill = $("playheadPill");
  const activeShotPill = $("activeShotPill");

  const thresholdRange = $("thresholdRange");
  const thresholdOut = $("thresholdOut");
  const duckingRange = $("duckingRange");
  const duckingOut = $("duckingOut");
  const voiceSelect = $("voiceSelect");
  const speedRange = $("speedRange");
  const speedOut = $("speedOut");
  const maxTokRange = $("maxTokRange");
  const maxTokOut = $("maxTokOut");

  const stitchWavBtn = $("stitchWavBtn");
  const stitchedAudioPlayer = $("stitchedAudioPlayer");
  const wavMetaPill = $("wavMetaPill");

  const filmstripEl = $("filmstrip");
  const filmstripCountPill = $("filmstripCountPill");
  const cueListEl = $("cueList");

  const dlVttBtn = $("dlVttBtn");
  const copyVttBtn = $("copyVttBtn");
  const dlMdBtn = $("dlMdBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const dlJsonBtn = $("dlJsonBtn");
  const dlWavBtn = $("dlWavBtn");

  // Populate 8 KittenTTS voices
  voiceSelect.replaceChildren(
    ...KITTEN_VOICES.map((v) =>
      el("option", { value: v.alias, textContent: `${v.alias} (${v.gender} · ${v.tone})` })
    ),
  );
  voiceSelect.value = "Bella";

  const STAGE_LABELS = Object.freeze({
    stage1: "Stage 1 (DINOv3 ViT-S/16)",
    stage2: "Stage 2 (ViT-GPT2 Captioner)",
    stage3: "Stage 3 (KittenTTS Nano 0.8)",
  });

  const clients = {
    stage1: new StageWorkerClient({
      label: STAGE_LABELS.stage1,
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["features"],
      supportsDispose: true,
      loadPayload: { type: "load", backend: "auto" },
    }),
    stage2: new StageWorkerClient({
      label: STAGE_LABELS.stage2,
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: false,
      loadPayload: { type: "load" },
    }),
    stage3: new StageWorkerClient({
      label: STAGE_LABELS.stage3,
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: true,
      loadPayload: { type: "load" },
    }),
  };

  const camGuard = createCamGuard({ maxDurationSec: 6 });

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;

  const loaders = {};
  let packBar = null;

  const state = {
    sourceKind: "reel", // "reel" | "video" | "burst"
    sourceTitle: SAMPLE_REELS[0].label,
    reelId: SAMPLE_REELS[0].id,
    reelImages: [],
    burstFrames: [],
    videoObjectUrl: null,
    durationSec: SAMPLE_REELS[0].durationSec,
    sampleIntervalSec: DEFAULT_SAMPLE_INTERVAL_SEC,
    cutThreshold: DEFAULT_CUT_THRESHOLD,
    duckingPct: 75,
    voice: "Bella",
    speed: 1.0,
    maxTokens: 24,
    narrateEnabled: true,
    ambientEnabled: true,

    sampledFrames: [],
    similarities: [],
    shotStats: null,
    cues: [], // [{ shotIndex, frameIndex, startSec, endSec, durationSec, cutCosine, isOpening, thumbDataUrl, captionDataUrl, text, captionTokens, captionMs, captionStreaming, pcm, wav, ttsVoice, ttsDurationSec, ttsRms, ttsMs, audioStale }]
    activeShotIndex: 0,
    stitchedTrack: null, // { wavBytes, durationSec, rms, peak, finite, placedCues }
    stitchedWavUrl: null,
    vttTrackUrl: null,

    playheadSec: 0,
    playing: false,
    speakingCueIndex: -1,

    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    stageInfo: { stage1: null, stage2: null, stage3: null },
    busy: { stage1: false, stage2: false, stage3: false, pipeline: false },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },

    packing: false,
    pendingAction: null,
    readingFile: false,
    hasInputError: false,
    inputErrorMsg: null,
    sourceVersion: 0,
    runSeq: 0,
    autoRunTimer: null,
    pageUnloading: false,
  };

  const pendingBlobUrls = new Set();
  const trackUrl = (url) => {
    if (url) pendingBlobUrls.add(url);
    return url;
  };
  const revokeUrl = (url) => {
    if (!url) return;
    pendingBlobUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URLs.
    }
  };

  // Scratch offscreen canvases (reused cleanly for DINOv3 224x224 & ViT-GPT2 thumbnails)
  const dinoCanvas = document.createElement("canvas");
  dinoCanvas.width = DINO_INPUT_EDGE;
  dinoCanvas.height = DINO_INPUT_EDGE;
  const dinoCtx = dinoCanvas.getContext("2d", { willReadFrequently: true });

  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = THUMB_WIDTH;
  thumbCanvas.height = THUMB_HEIGHT;
  const thumbCtx = thumbCanvas.getContext("2d");

  const capCanvas = document.createElement("canvas");
  capCanvas.width = 448;
  capCanvas.height = 252;
  const capCtx = capCanvas.getContext("2d");

  // Web Audio playback state
  let audioCtx = null;
  let activeVoiceNode = null;
  let activeVoiceEndTime = 0;
  let ambientOscs = [];
  let ambientGain = null;
  let playbackRaf = 0;
  let lastFrameTs = 0;
  const triggeredCuesThisPlay = new Set();

  function ensureAudioCtx() {
    if (audioCtx) return audioCtx;
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AC) return null;
    audioCtx = new AC();
    return audioCtx;
  }

  function anyBusy() {
    return state.busy.stage1 || state.busy.stage2 || state.busy.stage3 || state.busy.pipeline;
  }

  function setStatus(text, tone = "") {
    statusEl.textContent = text;
    statusEl.classList.remove("ok", "err");
    if (tone === "ok") statusEl.classList.add("ok");
    if (tone === "err") statusEl.classList.add("err");
  }

  function setBatchProgress(value, max = 100) {
    if (max <= 0) {
      batchProgress.hidden = true;
      batchProgress.value = 0;
      return;
    }
    batchProgress.hidden = false;
    batchProgress.max = max;
    batchProgress.value = clampNumber(value, 0, max, 0);
  }

  function handleInputError(err) {
    const msg = String(err?.message || err || "Could not load video source.");
    state.hasInputError = true;
    state.inputErrorMsg = msg;
    setStatus(msg, "err");
    syncControls();
  }

  function triggerBlobDownload(filename, data, mime) {
    const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
    const url = trackUrl(URL.createObjectURL(blob));
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => revokeUrl(url), 1500);
  }

  // ── Native <track kind="descriptions"> WebVTT Sync ─────────────────────────

  function refreshWebVttTrack() {
    const vtt = formatWebVtt(state.cues, {
      headerNote: `${state.sourceTitle} — Video Narrator Audio Descriptions`,
    });
    if (state.vttTrackUrl) {
      revokeUrl(state.vttTrackUrl);
      state.vttTrackUrl = null;
    }
    const blob = new Blob([vtt], { type: "text/vtt;charset=utf-8" });
    state.vttTrackUrl = trackUrl(URL.createObjectURL(blob));
    adTrack.src = state.vttTrackUrl;
    if (stageVideo.textTracks && stageVideo.textTracks.length > 0) {
      stageVideo.textTracks[0].mode = "showing";
    }
    return vtt;
  }

  // ── Video / Reel Frame Rendering ───────────────────────────────────────────

  function getActiveReel() {
    return SAMPLE_REELS.find((r) => r.id === state.reelId) || SAMPLE_REELS[0];
  }

  function drawReelAtTime(ctx, width, height, tSec) {
    const pal = readThemePalette();
    ctx.fillStyle = pal.bgSec;
    ctx.fillRect(0, 0, width, height);

    if (state.sourceKind === "burst" && state.burstFrames.length > 0) {
      let chosen = state.burstFrames[0];
      for (const bf of state.burstFrames) {
        if (bf.timeSec <= tSec + 0.01) chosen = bf;
      }
      if (chosen?.img) {
        const rect = computeKenBurnsFrameRect(
          chosen.img.naturalWidth || width,
          chosen.img.naturalHeight || height,
          width,
          height,
          0,
          { startScale: 1, endScale: 1 },
        );
        ctx.drawImage(chosen.img, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, width, height);
      }
      return;
    }

    const reel = getActiveReel();
    const t = clampNumber(tSec, 0, Math.max(0.01, reel.durationSec - 0.001), 0);
    let shotIdx = reel.shots.findIndex((s) => t >= s.startSec && t < s.endSec);
    if (shotIdx < 0) shotIdx = reel.shots.length - 1;
    const shot = reel.shots[shotIdx];
    const img = state.reelImages[shotIdx];
    if (!shot || !img) return;

    const span = Math.max(0.1, shot.endSec - shot.startSec);
    const localProgress = clampNumber((t - shot.startSec) / span, 0, 1, 0);
    const rect = computeKenBurnsFrameRect(
      img.naturalWidth || 1280,
      img.naturalHeight || 720,
      width,
      height,
      localProgress,
      shot.motion,
    );
    ctx.drawImage(img, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, width, height);
  }

  function renderViewportAt(tSec) {
    if (camGuard.recording) return;
    if (state.sourceKind === "video") {
      reelCanvas.hidden = true;
      stageVideo.hidden = false;
      if (!state.playing && stageVideo.readyState >= 1) {
        const clamped = clampNumber(tSec, 0, Math.max(0, state.durationSec - 0.05), 0);
        if (Math.abs((stageVideo.currentTime || 0) - clamped) > 0.08) {
          try {
            stageVideo.currentTime = clamped;
          } catch {
            // Ignore seek before ready.
          }
        }
      }
    } else {
      stageVideo.hidden = true;
      reelCanvas.hidden = false;
      const ctx = reelCanvas.getContext("2d");
      if (ctx) drawReelAtTime(ctx, reelCanvas.width, reelCanvas.height, tSec);
    }
    updateActiveCueOverlay(tSec);
  }

  function findCueIndexAtTime(tSec) {
    if (!state.cues.length) return -1;
    for (let i = 0; i < state.cues.length; i++) {
      const c = state.cues[i];
      if (tSec >= c.startSec - 0.01 && tSec < c.endSec) return i;
    }
    return state.cues.length - 1;
  }

  function updateActiveCueOverlay(tSec) {
    const idx = findCueIndexAtTime(tSec);
    if (idx >= 0 && idx !== state.activeShotIndex) {
      state.activeShotIndex = idx;
      highlightActiveShotNodes();
    }
    const cue = idx >= 0 ? state.cues[idx] : null;
    if (!cue) {
      adShotBadge.textContent = "Ready";
      adCaptionText.textContent =
        "Click Download & Generate (~300 MB) above to detect scene cuts, stream scene descriptions, and synthesize spoken Audio Descriptions.";
      adBar.classList.remove("is-speaking");
      activeShotPill.textContent = "Shot –";
      return;
    }

    const timeRange = `${formatClockSec(cue.startSec)}–${formatClockSec(cue.endSec)}`;
    adShotBadge.textContent = `Shot ${idx + 1} · ${timeRange}`;
    activeShotPill.textContent = `Shot ${idx + 1}/${state.cues.length}`;
    const desc = String(cue.text || "").trim();
    adCaptionText.textContent = desc ||
      (cue.captionStreaming ? "Streaming ViT-GPT2 tokens…" : "Awaiting Stage 2 scene caption…");
    adBar.classList.toggle("is-speaking", state.speakingCueIndex === idx);
  }

  function highlightActiveShotNodes() {
    for (const btn of filmstripEl.querySelectorAll(".vn-film-btn")) {
      const i = Number(btn.dataset.shotIndex);
      if (i === state.activeShotIndex) btn.setAttribute("aria-current", "true");
      else btn.removeAttribute("aria-current");
    }
    for (const card of cueListEl.querySelectorAll(".vn-cue-card")) {
      const i = Number(card.dataset.shotIndex);
      card.classList.toggle("is-active", i === state.activeShotIndex);
      card.classList.toggle("is-speaking", i === state.speakingCueIndex);
    }
  }

  // ── DINOv3 Cosine Similarity Timeline Canvas ───────────────────────────────

  function drawTimelineCanvas() {
    const rect = timelineCanvas.getBoundingClientRect();
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const cssW = Math.max(260, Math.round(rect.width || 620));
    const cssH = Math.max(88, Math.round(rect.height || 106));
    if (timelineCanvas.width !== cssW * dpr || timelineCanvas.height !== cssH * dpr) {
      timelineCanvas.width = cssW * dpr;
      timelineCanvas.height = cssH * dpr;
    }
    const ctx = timelineCanvas.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);

    const pal = readThemePalette();
    const geom = computeTimelineGeometry(cssW, cssH);
    const dur = Math.max(0.2, state.durationSec || 12);
    const xOf = (t) => geom.plotX + clampNumber(t / dur, 0, 1, 0) * geom.plotW;
    const yOf = (cos) => geom.plotY + (1 - clampNumber(cos, 0, 1, 0)) * geom.plotH;

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // Subtle alternating shot bands
    for (let i = 0; i < state.cues.length; i++) {
      const c = state.cues[i];
      const x0 = xOf(c.startSec);
      const x1 = xOf(c.endSec);
      ctx.save();
      ctx.globalAlpha = i === state.activeShotIndex ? 0.16 : (i % 2 === 0 ? 0.06 : 0.02);
      ctx.fillStyle = i === state.activeShotIndex ? pal.accent : pal.muted;
      ctx.fillRect(x0, geom.plotY, Math.max(1, x1 - x0), geom.plotH);
      ctx.restore();

      // Narrated audio coverage bar along bottom of plot
      if (c.pcm && c.ttsDurationSec > 0) {
        const ax1 = xOf(Math.min(dur, c.startSec + c.ttsDurationSec));
        ctx.save();
        ctx.globalAlpha = 0.35;
        ctx.fillStyle = pal.good;
        ctx.fillRect(x0, geom.plotY + geom.plotH - 6, Math.max(3, ax1 - x0), 6);
        ctx.restore();
      }
    }

    // Horizontal grid & Y axis labels (1.0, 0.5, 0.0)
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of [1.0, 0.5, 0.0]) {
      const y = Math.round(yOf(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(geom.plotX, y);
      ctx.lineTo(geom.plotX + geom.plotW, y);
      ctx.stroke();
      ctx.fillText(v.toFixed(1), geom.plotX - 6, y);
    }

    // Cut threshold dashed line
    const yThresh = yOf(state.cutThreshold);
    ctx.save();
    ctx.strokeStyle = pal.warn;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(geom.plotX, yThresh);
    ctx.lineTo(geom.plotX + geom.plotW, yThresh);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = pal.warn;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(
      `Cut < ${state.cutThreshold.toFixed(2)}`,
      geom.plotX + 4,
      Math.max(12, yThresh - 2),
    );
    ctx.restore();

    // DINOv3 consecutive frame cosine curve + cut markers
    if (state.similarities.length > 0) {
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < state.similarities.length; i++) {
        const pt = state.similarities[i];
        const x = xOf(pt.timeSec);
        const y = yOf(pt.cosine);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      for (const pt of state.similarities) {
        const x = xOf(pt.timeSec);
        const y = yOf(pt.cosine);
        if (pt.isCut && !pt.isOpening) {
          ctx.save();
          ctx.strokeStyle = pal.bad;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(x, geom.plotY);
          ctx.lineTo(x, geom.plotY + geom.plotH);
          ctx.stroke();
          ctx.restore();
        }
        ctx.fillStyle = pt.isCut ? (pt.isOpening ? pal.good : pal.bad) : pal.accent;
        ctx.beginPath();
        ctx.arc(x, y, pt.isCut ? 4.2 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "500 11px system-ui, -apple-system, sans-serif";
      ctx.fillText(
        "Run Stage 1 (DINOv3 ViT-S/16) to plot consecutive frame cosine similarity & shot cuts",
        geom.plotX + geom.plotW / 2,
        geom.plotY + geom.plotH / 2,
      );
    }

    // Time ticks along bottom
    ctx.fillStyle = pal.muted;
    ctx.font = "500 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "top";
    const tickCount = 4;
    for (let i = 0; i <= tickCount; i++) {
      const t = (dur * i) / tickCount;
      const x = xOf(t);
      ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
      ctx.fillText(`${t.toFixed(1)}s`, x, geom.plotY + geom.plotH + 6);
    }

    // Playhead indicator
    const px = xOf(state.playheadSec);
    ctx.strokeStyle = pal.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, geom.plotY - 4);
    ctx.lineTo(px, geom.plotY + geom.plotH + 2);
    ctx.stroke();

    ctx.restore();
  }

  // ── Filmstrip & Editable Cue Cards Rendering (zero innerHTML) ──────────────

  function renderFilmstrip() {
    filmstripCountPill.textContent = `${state.cues.length} shot${
      state.cues.length === 1 ? "" : "s"
    }`;
    if (!state.cues.length) {
      filmstripEl.replaceChildren(
        el("p", {
          class: "vn-empty-msg",
          textContent:
            "Detected shot-cut keyframes will appear here with DINOv3 cosine drop badges.",
        }),
      );
      return;
    }

    filmstripEl.replaceChildren(
      ...state.cues.map((cue, idx) => {
        const cutLabel = cue.isOpening || cue.cutCosine == null
          ? "Opening shot"
          : `Cut cos ${cue.cutCosine.toFixed(2)}`;
        const statusLabel = cue.pcm ? "AD Ready" : cue.text ? "Captioned" : "Detected";

        const btn = el(
          "button",
          {
            type: "button",
            class: "vn-film-btn",
            "data-shot-index": String(idx),
            "aria-current": idx === state.activeShotIndex ? "true" : null,
            "aria-label": `Jump to Shot ${idx + 1} at ${
              formatClockSec(cue.startSec)
            }, ${cutLabel}, ${statusLabel}`,
          },
          cue.thumbDataUrl
            ? el("img", {
              class: "vn-film-thumb",
              src: cue.thumbDataUrl,
              alt: `Shot ${idx + 1} keyframe at ${formatClockSec(cue.startSec)}`,
              width: String(THUMB_WIDTH),
              height: String(THUMB_HEIGHT),
            })
            : null,
          el(
            "span",
            { class: "vn-film-meta" },
            el("span", { textContent: `#${idx + 1} · ${formatClockSec(cue.startSec)}` }),
            el("span", { textContent: statusLabel }),
          ),
          el("span", { class: "vn-film-cut", textContent: cutLabel }),
        );
        btn.addEventListener("click", () => {
          seekToTime(cue.startSec);
          const card = cueListEl.querySelector(`.vn-cue-card[data-shot-index="${idx}"]`);
          card?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
        });
        return el("div", { class: "vn-film-slot", "data-shot-index": String(idx) }, btn);
      }),
    );
  }

  function renderCueCards() {
    if (!state.cues.length) {
      cueListEl.replaceChildren(
        el("p", {
          class: "vn-empty-msg",
          textContent:
            "Click 'Generate Narration' (or 'Detect Cuts') to segment scenes, write descriptions, and synthesize voice narration.",
        }),
      );
      return;
    }

    cueListEl.replaceChildren(
      ...state.cues.map((cue, idx) => {
        const taId = `cue-text-${idx}`;
        const cutPill = el("span", {
          class: `vn-mono-pill ${cue.isOpening ? "is-good" : "is-warn"}`,
          textContent: cue.isOpening || cue.cutCosine == null
            ? "Opening Shot"
            : `cos ${cue.cutCosine.toFixed(3)} < ${state.cutThreshold.toFixed(2)}`,
        });

        const captionMeta = cue.captionStreaming
          ? "Streaming…"
          : Number.isFinite(cue.captionTokens)
          ? `${cue.captionTokens} tok · ${cue.captionMs} ms`
          : "Pending Stage 2";
        const ttsMeta = cue.pcm
          ? `${cue.ttsVoice} · ${cue.ttsDurationSec.toFixed(2)}s · RMS ${cue.ttsRms.toFixed(3)}`
          : "Pending Stage 3";

        const ta = el("textarea", {
          id: taId,
          class: "vn-cue-textarea",
          rows: "2",
          value: cue.text || "",
          placeholder: "Scene audio description / alt text…",
          "aria-label": `Shot ${idx + 1} audio description and alt text`,
        });
        ta.addEventListener("input", () => {
          cue.text = ta.value;
          cue.audioStale = true;
          refreshWebVttTrack();
          updateActiveCueOverlay(state.playheadSec);
          syncControls();
        });

        const seekBtn = el("button", {
          type: "button",
          class: "secondary",
          textContent: `Seek ${formatClockSec(cue.startSec)}`,
        });
        seekBtn.addEventListener("click", () => seekToTime(cue.startSec));

        const regenBtn = el("button", {
          type: "button",
          class: "secondary",
          disabled: !state.ready.stage2 || anyBusy(),
          textContent: cue.text ? "Regenerate Caption" : "Caption Shot",
          "data-cue-regen": String(idx),
        });
        regenBtn.addEventListener("click", () => void captionSingleShot(idx));

        const auditionBtn = el("button", {
          type: "button",
          class: cue.pcm && !cue.audioStale ? "secondary" : "",
          disabled: (!cue.pcm && !state.ready.stage3) || !String(cue.text || "").trim() ||
            anyBusy(),
          textContent: cue.pcm && !cue.audioStale ? "▶ Audition Voice" : "Synthesize & Audition",
          "data-cue-audition": String(idx),
        });
        auditionBtn.addEventListener("click", () => void auditionSingleCue(idx));

        const dlCueWavBtn = el("button", {
          type: "button",
          class: "secondary",
          disabled: !cue.wav,
          textContent: "Cue .WAV",
        });
        dlCueWavBtn.addEventListener("click", () => {
          if (!cue.wav) return;
          triggerBlobDownload(`video-narrator-shot-${idx + 1}.wav`, cue.wav, "audio/wav");
        });

        return el(
          "article",
          {
            class: `vn-cue-card${idx === state.activeShotIndex ? " is-active" : ""}${
              idx === state.speakingCueIndex ? " is-speaking" : ""
            }`,
            "data-shot-index": String(idx),
          },
          el(
            "div",
            { class: "vn-cue-head" },
            el(
              "div",
              { class: "vn-cue-badges" },
              el("span", {
                class: "vn-mono-pill is-accent",
                textContent: `Shot ${idx + 1} · ${formatClockSec(cue.startSec)}–${
                  formatClockSec(cue.endSec)
                }`,
              }),
              cutPill,
            ),
            el(
              "div",
              { class: "vn-cue-badges" },
              el("span", {
                class: "vn-mono-pill",
                "data-cue-cap-meta": String(idx),
                textContent: captionMeta,
              }),
              el("span", {
                class: `vn-mono-pill${cue.pcm ? " is-good" : ""}`,
                "data-cue-tts-meta": String(idx),
                textContent: ttsMeta,
              }),
            ),
          ),
          el("label", {
            class: "vn-cue-label",
            for: taId,
            textContent: `Editable Audio Description / Alt Text (Shot ${idx + 1})`,
          }),
          ta,
          el("div", { class: "vn-cue-actions" }, seekBtn, regenBtn, auditionBtn, dlCueWavBtn),
        );
      }),
    );
  }

  function updateDiagnostics() {
    diagFrames.textContent = state.sampledFrames.length
      ? `${state.sampledFrames.length} @ ${state.sampleIntervalSec}s`
      : "–";
    diagShots.textContent = state.cues.length
      ? `${state.cues.length} shots (${Math.max(0, state.cues.length - 1)} cuts)`
      : "Awaiting DINOv3";
    diagShots.className = state.cues.length ? "good" : "";

    const minCos = state.shotStats?.minCosine;
    diagMinCos.textContent = minCos != null
      ? `${minCos.toFixed(3)} (thr ${state.cutThreshold.toFixed(2)})`
      : "–";

    const captioned = state.cues.filter((c) => String(c.text || "").trim().length > 0).length;
    const narrated = state.cues.filter((c) => c.pcm && c.pcm.length > 0).length;
    diagNarrated.textContent = state.cues.length
      ? `${captioned}/${state.cues.length} cap · ${narrated}/${state.cues.length} AD`
      : "Awaiting Stage 2 & 3";
    diagNarrated.className = narrated > 0 && narrated === state.cues.length ? "good" : "";

    const parts = [];
    if (state.timings.stage1Ms != null) parts.push(`S1 ${state.timings.stage1Ms}ms`);
    if (state.timings.stage2Ms != null) parts.push(`S2 ${state.timings.stage2Ms}ms`);
    if (state.timings.stage3Ms != null) parts.push(`S3 ${state.timings.stage3Ms}ms`);
    diagLatency.textContent = parts.length ? parts.join(" · ") : "–";
  }

  function syncControls() {
    const busy = anyBusy();
    const blocked = busy || state.readingFile || state.hasInputError;
    const hasCues = state.cues.length > 0;
    const hasCaptions = state.cues.some((c) => String(c.text || "").trim().length > 0);
    const hasAudio = state.cues.some((c) => c.pcm && c.pcm.length > 0);

    const packSnap = packBar?.getSnapshot?.() || null;
    const s1Snap = state.stageSnap.stage1 || loaders.stage1?.getSnapshot?.() || null;
    const s2Snap = state.stageSnap.stage2 || loaders.stage2?.getSnapshot?.() || null;
    const s3Snap = state.stageSnap.stage3 || loaders.stage3?.getSnapshot?.() || null;
    const s1Busy = Boolean(s1Snap?.isBusy);
    const s2Busy = Boolean(s2Snap?.isBusy);
    const s3Busy = Boolean(s3Snap?.isBusy);
    const anyModelBusy = state.packing || s1Busy || s2Busy || s3Busy;
    const allReady = state.ready.stage1 && state.ready.stage2 && state.ready.stage3;
    const remainingMB = Math.round(
      packSnap?.remainingDownloadMB > 0
        ? packSnap.remainingDownloadMB
        : (state.ready.stage1 ? 0 : DINOV3_SIZE_MB) +
          (state.ready.stage2 ? 0 : CAPTION_SIZE_MB) +
          (state.ready.stage3 ? 0 : TTS_SIZE_MB),
    );
    const allCachedOrReady = Boolean(
      packSnap && packSnap.downloadCount === 0 && packSnap.releasedCount > 0,
    );

    runPipelineBtn.disabled = blocked || anyModelBusy;
    if (anyModelBusy) {
      const pct = packSnap?.progress?.percent;
      runPipelineBtn.textContent = pct != null
        ? `Preparing models (${pct}%)…`
        : "Preparing models…";
    } else if (allReady) {
      runPipelineBtn.textContent = "Generate Narration";
    } else if (allCachedOrReady) {
      runPipelineBtn.textContent = "Load & Generate (0 B)";
    } else if (state.ready.stage1) {
      runPipelineBtn.textContent = remainingMB > 0
        ? `Generate & Fetch (~${remainingMB} MB)`
        : "Generate Narration";
    } else {
      runPipelineBtn.textContent = `Download & Generate (~${
        Math.round(remainingMB || TOTAL_PACK_SIZE_MB)
      } MB)`;
    }

    detectShotsBtn.disabled = blocked || anyModelBusy;
    if (s1Busy) {
      detectShotsBtn.textContent = "Loading DINOv3…";
    } else if (state.ready.stage1) {
      detectShotsBtn.textContent = "Detect Cuts";
    } else if (s1Snap?.isReleased) {
      detectShotsBtn.textContent = "Load & Detect Cuts (0 B)";
    } else {
      detectShotsBtn.textContent = `Detect Cuts (~${Math.round(DINOV3_SIZE_MB)} MB)`;
    }

    captionAllBtn.disabled = blocked || anyModelBusy;
    if (s2Busy) {
      captionAllBtn.textContent = "Loading ViT-GPT2…";
    } else if (state.ready.stage2) {
      captionAllBtn.textContent = "Describe Scenes";
    } else if (s2Snap?.isReleased) {
      captionAllBtn.textContent = "Load & Describe (0 B)";
    } else {
      captionAllBtn.textContent = `Describe (~${Math.round(CAPTION_SIZE_MB)} MB)`;
    }

    narrateAllBtn.disabled = blocked || anyModelBusy;
    if (s3Busy) {
      narrateAllBtn.textContent = "Loading KittenTTS…";
    } else if (state.ready.stage3) {
      narrateAllBtn.textContent = "Synthesize Voice";
    } else if (s3Snap?.isReleased) {
      narrateAllBtn.textContent = "Load & Narrate (0 B)";
    } else {
      narrateAllBtn.textContent = `Narrate (~${Math.round(TTS_SIZE_MB)} MB)`;
    }

    stitchWavBtn.disabled = blocked || !hasAudio;

    playBtn.disabled = state.readingFile || state.hasInputError || camGuard.recording;
    playBtn.textContent = state.playing ? "⏸ Pause" : "▶ Play with AD";
    stopBtn.disabled = state.readingFile || state.hasInputError || camGuard.recording;

    camBtn.classList.toggle("is-recording", camGuard.recording);
    camBtn.setAttribute("aria-pressed", String(camGuard.recording));
    camBtn.textContent = camGuard.recording
      ? "■ Stop Webcam Clip"
      : camGuard.starting
      ? "Opening Camera…"
      : "Record Webcam (6s)";
    camBtn.disabled = busy || state.readingFile;

    dlVttBtn.disabled = !hasCaptions;
    copyVttBtn.disabled = !hasCaptions;
    dlMdBtn.disabled = !hasCues;
    dlCsvBtn.disabled = !hasCues;
    dlJsonBtn.disabled = !hasCues;
    dlWavBtn.disabled = !state.stitchedTrack;

    thresholdOut.textContent = state.cutThreshold.toFixed(2);
    thresholdRange.setAttribute(
      "aria-valuetext",
      `Cosine threshold ${state.cutThreshold.toFixed(2)}`,
    );
    duckingOut.textContent = `${state.duckingPct}%`;
    duckingRange.setAttribute(
      "aria-valuetext",
      `Duck original audio by ${state.duckingPct} percent`,
    );
    speedOut.textContent = `${state.speed.toFixed(2)}×`;
    speedRange.setAttribute("aria-valuetext", `${state.speed.toFixed(2)} times normal speed`);
    maxTokOut.textContent = `${state.maxTokens} tok`;
    maxTokRange.setAttribute("aria-valuetext", `Maximum ${state.maxTokens} tokens per caption`);

    playheadPill.textContent = `${formatClockSec(state.playheadSec)} / ${
      formatClockSec(state.durationSec)
    }`;
    timelineCanvas.setAttribute("aria-valuemax", String(Math.round(state.durationSec * 10) / 10));
    timelineCanvas.setAttribute("aria-valuenow", String(Math.round(state.playheadSec * 10) / 10));

    sourceMetaPill.textContent = `${state.sourceTitle} · ${
      state.durationSec.toFixed(1)
    }s · 0 bytes uploaded`;

    for (const btn of sampleRow.querySelectorAll("button[data-reel-id]")) {
      btn.setAttribute(
        "aria-pressed",
        String(state.sourceKind === "reel" && btn.dataset.reelId === state.reelId),
      );
    }

    for (const btn of cueListEl.querySelectorAll("button[data-cue-regen]")) {
      btn.disabled = blocked || !state.ready.stage2;
    }
    for (const btn of cueListEl.querySelectorAll("button[data-cue-audition]")) {
      const idx = Number(btn.dataset.cueAudition);
      const cue = state.cues[idx];
      const hasText = Boolean(String(cue?.text || "").trim());
      btn.disabled = blocked || !hasText || (!cue?.pcm && !state.ready.stage3);
    }

    updateDiagnostics();
  }

  function renderAll() {
    renderViewportAt(state.playheadSec);
    drawTimelineCanvas();
    renderFilmstrip();
    renderCueCards();
    updateActiveCueOverlay(state.playheadSec);
    syncControls();
  }

  // ── Synchronized Video / Reel Playback + KittenTTS Ducking Audio Engine ────

  function stopVoicePlayback() {
    if (activeVoiceNode) {
      try {
        activeVoiceNode.stop();
      } catch {
        // Ignore already-stopped AudioBufferSourceNode.
      }
      activeVoiceNode = null;
    }
    activeVoiceEndTime = 0;
    state.speakingCueIndex = -1;
    adBar.classList.remove("is-speaking");
    highlightActiveShotNodes();
  }

  function stopAmbientBed() {
    for (const osc of ambientOscs) {
      try {
        osc.stop();
      } catch {
        // Ignore stop errors.
      }
    }
    ambientOscs = [];
    ambientGain = null;
  }

  function startAmbientBed() {
    stopAmbientBed();
    if (!state.ambientEnabled || state.sourceKind !== "reel") return;
    const ctx = ensureAudioCtx();
    if (!ctx) return;
    if (ctx.state === "suspended") void ctx.resume().catch(() => {});

    const reel = getActiveReel();
    const master = ctx.createGain();
    master.gain.value = 0.045;
    master.connect(ctx.destination);
    ambientGain = master;

    for (const hz of reel.ambientHz || [174.61, 220.0]) {
      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.value = hz;
      const g = ctx.createGain();
      g.gain.value = 0.33;
      osc.connect(g);
      g.connect(master);
      osc.start();
      ambientOscs.push(osc);
    }
  }

  function playPcmCue(pcm, cueIndex = -1) {
    if (!pcm || !pcm.length) return false;
    const ctx = ensureAudioCtx();
    if (!ctx) return false;
    if (ctx.state === "suspended") void ctx.resume().catch(() => {});

    stopVoicePlayback();
    const buf = ctx.createBuffer(1, pcm.length, TTS_SAMPLE_RATE);
    buf.getChannelData(0).set(pcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    activeVoiceNode = src;
    activeVoiceEndTime = ctx.currentTime + buf.duration;
    state.speakingCueIndex = cueIndex;
    adBar.classList.add("is-speaking");
    highlightActiveShotNodes();

    src.addEventListener("ended", () => {
      if (activeVoiceNode === src) {
        activeVoiceNode = null;
        activeVoiceEndTime = 0;
        state.speakingCueIndex = -1;
        adBar.classList.remove("is-speaking");
        highlightActiveShotNodes();
      }
    });
    src.start();
    return true;
  }

  function applyLiveDucking(tSec) {
    const windows = state.cues
      .filter((c) => c.pcm && c.ttsDurationSec > 0)
      .map((c) => ({ startSec: c.startSec, endSec: c.startSec + c.ttsDurationSec }));
    const isSpeakingNow = Boolean(
      activeVoiceNode && audioCtx && audioCtx.currentTime < activeVoiceEndTime,
    );
    const duckGain = state.narrateEnabled && isSpeakingNow
      ? computeDuckingGain(tSec, windows, state.duckingPct)
      : 1.0;

    if (state.sourceKind === "video") {
      stageVideo.volume = clampNumber(duckGain, 0, 1, 1);
    }
    if (ambientGain && audioCtx) {
      ambientGain.gain.setTargetAtTime(0.045 * duckGain, audioCtx.currentTime, 0.04);
    }
  }

  function stopPlayback({ resetToStart = false } = {}) {
    state.playing = false;
    if (playbackRaf) {
      cancelAnimationFrame(playbackRaf);
      playbackRaf = 0;
    }
    if (state.sourceKind === "video") {
      try {
        stageVideo.pause();
      } catch {
        // Ignore pause errors.
      }
      stageVideo.volume = 1;
    }
    stopVoicePlayback();
    stopAmbientBed();
    triggeredCuesThisPlay.clear();
    if (resetToStart) {
      state.playheadSec = 0;
      if (state.sourceKind === "video" && stageVideo.readyState >= 1) {
        try {
          stageVideo.currentTime = 0;
        } catch {
          // Ignore seek errors.
        }
      }
    }
    renderViewportAt(state.playheadSec);
    drawTimelineCanvas();
    syncControls();
  }

  function startPlayback() {
    if (state.playing || state.readingFile || state.hasInputError) return;
    if (state.playheadSec >= state.durationSec - 0.08) {
      state.playheadSec = 0;
    }
    triggeredCuesThisPlay.clear();
    for (let i = 0; i < state.cues.length; i++) {
      if (state.cues[i].startSec < state.playheadSec - 0.15) {
        triggeredCuesThisPlay.add(i);
      }
    }
    state.playing = true;
    lastFrameTs = performance.now();

    if (state.sourceKind === "video") {
      stageVideo.currentTime = clampNumber(
        state.playheadSec,
        0,
        Math.max(0, state.durationSec - 0.05),
        0,
      );
      void stageVideo.play().catch(() => {});
    } else {
      startAmbientBed();
    }

    syncControls();

    const step = (now) => {
      if (!state.playing) return;
      const dt = Math.min(0.12, Math.max(0, (now - lastFrameTs) / 1000));
      lastFrameTs = now;

      if (state.sourceKind === "video") {
        state.playheadSec = Number(stageVideo.currentTime) || 0;
        if (stageVideo.ended || state.playheadSec >= state.durationSec - 0.04) {
          stopPlayback({ resetToStart: false });
          return;
        }
      } else {
        state.playheadSec += dt;
        if (state.playheadSec >= state.durationSec) {
          state.playheadSec = state.durationSec;
          stopPlayback({ resetToStart: false });
          return;
        }
      }

      if (state.narrateEnabled) {
        for (let i = 0; i < state.cues.length; i++) {
          const cue = state.cues[i];
          if (
            !triggeredCuesThisPlay.has(i) &&
            state.playheadSec >= cue.startSec &&
            cue.pcm &&
            cue.pcm.length > 0
          ) {
            triggeredCuesThisPlay.add(i);
            playPcmCue(cue.pcm, i);
          }
        }
      }

      applyLiveDucking(state.playheadSec);
      renderViewportAt(state.playheadSec);
      drawTimelineCanvas();
      playheadPill.textContent = `${formatClockSec(state.playheadSec)} / ${
        formatClockSec(state.durationSec)
      }`;
      playbackRaf = requestAnimationFrame(step);
    };
    playbackRaf = requestAnimationFrame(step);
  }

  function seekToTime(tSec) {
    state.playheadSec = clampNumber(tSec, 0, Math.max(0, state.durationSec), 0);
    if (state.sourceKind === "video" && stageVideo.readyState >= 1) {
      try {
        stageVideo.currentTime = clampNumber(
          state.playheadSec,
          0,
          Math.max(0, state.durationSec - 0.05),
          0,
        );
      } catch {
        // Ignore seek errors.
      }
    }
    renderViewportAt(state.playheadSec);
    drawTimelineCanvas();
    syncControls();
  }

  // ── Bundled Reel Selection & Credit Strip ──────────────────────────────────

  function updateCreditBar() {
    if (state.sourceKind === "reel") {
      const reel = getActiveReel();
      const parts = [el("strong", { textContent: "Verified Wikimedia Commons reel plates: " })];
      reel.shots.forEach((s, idx) => {
        if (idx > 0) parts.push(" · ");
        parts.push(
          el("a", {
            href: s.sourceUrl,
            target: "_blank",
            rel: "noopener",
            textContent: `${s.label} (${s.creator}, ${s.license})`,
          }),
        );
      });
      creditText.replaceChildren(...parts);
    } else if (state.sourceKind === "burst") {
      creditText.textContent =
        "Local webcam capture (processed strictly in memory — 0 bytes uploaded).";
    } else {
      creditText.textContent =
        `Local uploaded video: ${state.sourceTitle} (decoded strictly on-device — 0 bytes uploaded).`;
    }
  }

  function resetAnalysisForNewSource() {
    state.sampledFrames = [];
    state.similarities = [];
    state.shotStats = null;
    state.cues = [];
    state.activeShotIndex = 0;
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };
    clearStitchedTrack();
    refreshWebVttTrack();
  }

  function clearStitchedTrack() {
    state.stitchedTrack = null;
    if (state.stitchedWavUrl) {
      revokeUrl(state.stitchedWavUrl);
      state.stitchedWavUrl = null;
    }
    stitchedAudioPlayer.removeAttribute("src");
    stitchedAudioPlayer.load();
    wavMetaPill.textContent = "Awaiting Stage 3 synthesis";
  }

  async function selectSampleReel(reelId) {
    const reel = SAMPLE_REELS.find((r) => r.id === reelId) || SAMPLE_REELS[0];
    stopPlayback({ resetToStart: true });
    clearInputError(state);
    state.sourceVersion += 1;
    const myVer = state.sourceVersion;
    state.readingFile = true;
    syncControls();

    try {
      setStatus(`Loading bundled multi-shot reel “${reel.label}”…`);
      const imgs = await Promise.all(reel.shots.map((s) => loadImage(s.url)));
      if (myVer !== state.sourceVersion || state.pageUnloading) return;

      if (state.videoObjectUrl) {
        revokeUrl(state.videoObjectUrl);
        state.videoObjectUrl = null;
        stageVideo.removeAttribute("src");
        stageVideo.load();
      }

      state.sourceKind = "reel";
      state.reelId = reel.id;
      state.sourceTitle = reel.label;
      state.reelImages = imgs;
      state.burstFrames = [];
      state.durationSec = reel.durationSec;
      state.playheadSec = 0;
      resetAnalysisForNewSource();
      updateCreditBar();
      setStatus(
        `Loaded “${reel.label}” (${reel.durationSec.toFixed(1)}s · 4 scenes). ${
          state.ready.stage1
            ? "Click 'Generate Narration' or let auto-run detect scene cuts."
            : "Click Download & Generate (~300 MB) above — or Detect Cuts (~22 MB) — to begin locally."
        }`,
      );
      renderAll();
      if (state.ready.stage1 && !state.packing) {
        scheduleAutoRun();
      }
    } catch (err) {
      if (myVer === state.sourceVersion) handleInputError(err);
    } finally {
      if (myVer === state.sourceVersion) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── Local Video File Ingestion (try/catch/finally resetting readingFile + value) ─

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const file = files[0];

    stopPlayback({ resetToStart: true });
    clearInputError(state);
    state.sourceVersion += 1;
    const myVer = state.sourceVersion;
    state.readingFile = true;
    syncControls();

    try {
      const mime = String(file.type || "").toLowerCase();
      const nameLower = String(file.name || "").toLowerCase();
      const looksVideo = mime.startsWith("video/") ||
        /\.(mp4|webm|mov|m4v|ogv|mkv)$/i.test(nameLower);
      if (!looksVideo) {
        throw new Error(
          `Unsupported file "${
            file.name || "unknown"
          }". Drop or upload a video file (.mp4, .webm, .mov, .m4v).`,
        );
      }
      if (file.size === 0) {
        throw new Error("The selected video file is empty (0 bytes).");
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error(
          `Video exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1048576)} MB on-device safety limit.`,
        );
      }

      setStatus(`Decoding local video “${file.name}” on-device…`);
      const nextUrl = trackUrl(URL.createObjectURL(file));
      if (state.videoObjectUrl) revokeUrl(state.videoObjectUrl);
      state.videoObjectUrl = nextUrl;

      stageVideo.src = nextUrl;
      stageVideo.load();
      await waitForVideoMetadata(stageVideo);
      if (myVer !== state.sourceVersion || state.pageUnloading) return;

      const dur = clampNumber(stageVideo.duration, 0.5, 600, 12);
      state.sourceKind = "video";
      state.sourceTitle = file.name || "Uploaded Video";
      state.durationSec = dur;
      state.playheadSec = 0;
      state.burstFrames = [];
      resetAnalysisForNewSource();
      updateCreditBar();
      setStatus(
        `Loaded local video “${state.sourceTitle}” (${
          dur.toFixed(1)
        }s, ${stageVideo.videoWidth}×${stageVideo.videoHeight}).`,
        "ok",
      );
      renderAll();
      if (state.ready.stage1 && !state.packing) {
        scheduleAutoRun();
      }
    } catch (err) {
      if (myVer === state.sourceVersion) handleInputError(err);
    } finally {
      if (myVer === state.sourceVersion) {
        state.readingFile = false;
      }
      if (videoFileInput) videoFileInput.value = "";
      syncControls();
    }
  }

  // ── Stage 1: Frame Sampling + DINOv3 ViT-S/16 Shot-Cut Detection ───────────

  async function extractSampledFramePixels(tSec) {
    if (state.sourceKind === "video") {
      await seekVideoElement(stageVideo, tSec);
      const vw = stageVideo.videoWidth || 640;
      const vh = stageVideo.videoHeight || 360;
      const rect = computeKenBurnsFrameRect(vw, vh, DINO_INPUT_EDGE, DINO_INPUT_EDGE, 0, {
        startScale: 1,
        endScale: 1,
      });
      dinoCtx.fillStyle = "rgb(255 255 255)";
      dinoCtx.fillRect(0, 0, DINO_INPUT_EDGE, DINO_INPUT_EDGE);
      dinoCtx.drawImage(
        stageVideo,
        rect.sx,
        rect.sy,
        rect.sw,
        rect.sh,
        0,
        0,
        DINO_INPUT_EDGE,
        DINO_INPUT_EDGE,
      );

      thumbCtx.drawImage(stageVideo, 0, 0, THUMB_WIDTH, THUMB_HEIGHT);
      capCtx.drawImage(stageVideo, 0, 0, capCanvas.width, capCanvas.height);
    } else {
      drawReelAtTime(dinoCtx, DINO_INPUT_EDGE, DINO_INPUT_EDGE, tSec);
      drawReelAtTime(thumbCtx, THUMB_WIDTH, THUMB_HEIGHT, tSec);
      drawReelAtTime(capCtx, capCanvas.width, capCanvas.height, tSec);
    }

    const rgba = dinoCtx.getImageData(0, 0, DINO_INPUT_EDGE, DINO_INPUT_EDGE).data;
    const rgb = flattenRgbaToWhiteRgb(rgba, DINO_INPUT_EDGE, DINO_INPUT_EDGE);
    const thumbDataUrl = thumbCanvas.toDataURL("image/jpeg", 0.82);
    const captionDataUrl = capCanvas.toDataURL("image/jpeg", 0.88);
    return { rgb, thumbDataUrl, captionDataUrl };
  }

  function applyCutThresholdFromCache() {
    if (!state.sampledFrames.length) return null;
    const existingByFrame = new Map(state.cues.map((c) => [c.frameIndex, c]));
    const detected = detectShotBoundaries(state.sampledFrames, {
      threshold: state.cutThreshold,
      minShotGapSec: 0.4,
      durationSec: state.durationSec,
    });
    state.similarities = detected.similarities;
    state.shotStats = detected.stats;
    state.cues = detected.shots.map((shot) => {
      const prev = existingByFrame.get(shot.frameIndex);
      return {
        ...shot,
        text: prev?.text || "",
        captionTokens: prev?.captionTokens ?? null,
        captionMs: prev?.captionMs ?? null,
        captionStreaming: false,
        pcm: prev?.pcm || null,
        wav: prev?.wav || null,
        ttsVoice: prev?.ttsVoice || null,
        ttsDurationSec: prev?.ttsDurationSec ?? null,
        ttsRms: prev?.ttsRms ?? null,
        ttsMs: prev?.ttsMs ?? null,
        audioStale: Boolean(prev?.audioStale),
      };
    });
    state.activeShotIndex = Math.min(state.activeShotIndex, Math.max(0, state.cues.length - 1));
    refreshWebVttTrack();
    rebuildStitchedTrackIfReady();
    renderAll();
    return detected;
  }

  async function runStage1ShotDetection() {
    if (state.hasInputError || state.readingFile || !state.ready.stage1) return null;
    stopPlayback({ resetToStart: false });

    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    state.busy.stage1 = true;
    syncControls();

    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      const timestamps = computeSampleTimestamps(
        state.durationSec,
        state.sampleIntervalSec,
        MAX_SAMPLE_FRAMES,
      );
      const t0 = performance.now();
      const sampled = [];

      for (let i = 0; i < timestamps.length; i++) {
        if (isStale() || d1 !== clients.stage1.disposeSeq) return null;
        const tSec = timestamps[i];
        setStatus(
          `Stage 1 · DINOv3 embedding frame ${i + 1}/${timestamps.length} (${
            formatClockSec(tSec)
          })…`,
        );
        setBatchProgress(i, timestamps.length);

        const { rgb, thumbDataUrl, captionDataUrl } = await extractSampledFramePixels(tSec);
        if (isStale() || d1 !== clients.stage1.disposeSeq) return null;

        const feat = await clients.stage1.request(
          "extract",
          {
            rgb,
            width: DINO_INPUT_EDGE,
            height: DINO_INPUT_EDGE,
            includePatches: false,
          },
          { transfer: [rgb.buffer] },
        );
        if (isStale() || d1 !== clients.stage1.disposeSeq) return null;

        const vec = feat.fusedUnit instanceof Float32Array
          ? feat.fusedUnit
          : new Float32Array(feat.fusedUnit || feat.clsUnit || []);
        if (!vec.length || vec.some((v) => !Number.isFinite(v))) {
          throw new Error("DINOv3 returned invalid non-finite visual features.");
        }

        sampled.push({
          index: i,
          timeSec: tSec,
          embedding: vec,
          thumbDataUrl,
          captionDataUrl,
          inferMs: feat.ms,
        });

        await yieldToMain();
      }

      if (isStale()) return null;
      state.sampledFrames = sampled;
      state.timings.stage1Ms = Math.round(performance.now() - t0);
      const detected = applyCutThresholdFromCache();
      setBatchProgress(0, 0);
      setStatus(
        `Stage 1 DINOv3 embedded ${sampled.length} frames in ${state.timings.stage1Ms} ms — detected ${detected.shots.length} shots (${detected.stats.cutCount} cuts, min cosine ${
          detected.stats.minCosine?.toFixed(3) ?? "–"
        }).`,
        "ok",
      );
      return detected;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 1 DINOv3 shot detection failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.stage1 = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  // ── Stage 2: ViT-GPT2 Token-Streamed Scene & Alt-Text Captioning ───────────

  async function captionShotAt(idx, { myRun, mySrc, d2 }) {
    const cue = state.cues[idx];
    if (!cue) return null;
    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    cue.captionStreaming = true;
    cue.text = "";
    cue.audioStale = true;

    const ta = cueListEl.querySelector(`#cue-text-${idx}`);
    const capMetaEl = cueListEl.querySelector(`[data-cue-cap-meta="${idx}"]`);
    if (ta) ta.value = "";
    if (capMetaEl) capMetaEl.textContent = "Streaming…";

    let streamed = "";
    const res = await clients.stage2.request(
      "run",
      {
        image: cue.captionDataUrl || cue.thumbDataUrl,
        maxTokens: state.maxTokens,
      },
      {
        onToken: (msg) => {
          if (isStale()) return;
          streamed += msg.token || "";
          cue.text = streamed.trim();
          if (ta) ta.value = cue.text;
          if (idx === state.activeShotIndex) updateActiveCueOverlay(state.playheadSec);
        },
      },
    );
    if (isStale() || d2 !== clients.stage2.disposeSeq) return null;

    cue.captionStreaming = false;
    cue.text = String(res.caption || streamed || "").trim();
    cue.captionTokens = Number(res.tokens) || 0;
    cue.captionMs = Math.round(Number(res.ms) || 0);
    cue.audioStale = true;

    if (ta) ta.value = cue.text;
    if (capMetaEl) capMetaEl.textContent = `${cue.captionTokens} tok · ${cue.captionMs} ms`;
    refreshWebVttTrack();
    updateActiveCueOverlay(state.playheadSec);
    return res;
  }

  async function captionSingleShot(idx) {
    if (state.hasInputError || state.readingFile || !state.ready.stage2 || !state.cues[idx]) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d2 = clients.stage2.disposeSeq;
    state.busy.stage2 = true;
    syncControls();
    try {
      setStatus(`Stage 2 · Streaming ViT-GPT2 scene caption for Shot ${idx + 1}…`);
      const res = await captionShotAt(idx, { myRun, mySrc, d2 });
      if (!res) return null;
      await yieldToMain();
      renderFilmstrip();
      setStatus(
        `Shot ${idx + 1} captioned in ${res.ms} ms (${res.tokens} tokens): “${
          state.cues[idx].text
        }”`,
        "ok",
      );
      return res;
    } catch (err) {
      if (myRun !== state.runSeq || isDisposedError(err)) return null;
      setStatus(`Stage 2 captioning failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.stage2 = false;
        syncControls();
      }
    }
  }

  async function runStage2CaptionAll() {
    if (state.hasInputError || state.readingFile || !state.ready.stage2 || !state.cues.length) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d2 = clients.stage2.disposeSeq;
    state.busy.stage2 = true;
    syncControls();
    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      const t0 = performance.now();
      for (let i = 0; i < state.cues.length; i++) {
        if (isStale() || d2 !== clients.stage2.disposeSeq) return null;
        setStatus(`Stage 2 · ViT-GPT2 captioning Shot ${i + 1}/${state.cues.length}…`);
        setBatchProgress(i, state.cues.length);
        await captionShotAt(i, { myRun, mySrc, d2 });
        await yieldToMain();
      }
      if (isStale()) return null;
      state.timings.stage2Ms = Math.round(performance.now() - t0);
      setBatchProgress(0, 0);
      renderFilmstrip();
      renderCueCards();
      refreshWebVttTrack();
      setStatus(
        `Stage 2 ViT-GPT2 streamed scene descriptions for all ${state.cues.length} shots in ${state.timings.stage2Ms} ms.`,
        "ok",
      );
      return { count: state.cues.length, ms: state.timings.stage2Ms };
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 2 ViT-GPT2 captioning failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.stage2 = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  // ── Stage 3: KittenTTS Nano 0.8 Audio-Description Synthesis & WAV Stitching ─

  function rebuildStitchedTrackIfReady() {
    const valid = state.cues.filter((c) => c.pcm && c.pcm.length > 0);
    if (!valid.length) {
      clearStitchedTrack();
      return null;
    }
    const stitched = stitchAudioDescriptionTrack(valid, {
      totalDurationSec: state.durationSec,
      sampleRate: TTS_SAMPLE_RATE,
      gapSec: 0.18,
    });
    const wavBytes = encodeWav16BitMono(stitched.pcm, TTS_SAMPLE_RATE);
    if (state.stitchedWavUrl) revokeUrl(state.stitchedWavUrl);
    state.stitchedWavUrl = trackUrl(
      URL.createObjectURL(new Blob([wavBytes], { type: "audio/wav" })),
    );
    state.stitchedTrack = {
      wavBytes,
      durationSec: stitched.durationSec,
      extendedSec: stitched.extendedSec,
      rms: stitched.rms,
      peak: stitched.peak,
      finite: stitched.finite,
      placedCues: stitched.placedCues,
    };
    stitchedAudioPlayer.src = state.stitchedWavUrl;
    wavMetaPill.textContent = `24 kHz WAV · ${
      stitched.durationSec.toFixed(1)
    }s · ${valid.length} cues · RMS ${stitched.rms.toFixed(3)}`;
    return state.stitchedTrack;
  }

  async function synthesizeCueAt(idx, { myRun, mySrc, d3 }) {
    const cue = state.cues[idx];
    if (!cue) return null;
    const text = String(cue.text || "").trim();
    if (!text) return null;
    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    const res = await clients.stage3.request("synthesize", {
      text,
      opts: { voice: state.voice, speed: state.speed, normalize: true },
    });
    if (isStale() || d3 !== clients.stage3.disposeSeq) return null;

    const pcm = res.pcm instanceof Float32Array ? res.pcm : new Float32Array(res.pcm || []);
    if (!pcm.length || !res.finite) {
      throw new Error(`KittenTTS produced invalid PCM for Shot ${idx + 1}.`);
    }

    cue.pcm = pcm;
    cue.wav = res.wav;
    cue.ttsVoice = res.inspection?.voiceAlias || state.voice;
    cue.ttsDurationSec = Number(res.durSec) || pcm.length / TTS_SAMPLE_RATE;
    cue.ttsRms = Number(res.rms) || 0;
    cue.ttsMs = Math.round(Number(res.ms) || 0);
    cue.audioStale = false;
    return res;
  }

  async function auditionSingleCue(idx) {
    const cue = state.cues[idx];
    if (!cue || !String(cue.text || "").trim()) return null;

    if (cue.pcm && !cue.audioStale && cue.ttsVoice === state.voice) {
      seekToTime(cue.startSec);
      playPcmCue(cue.pcm, idx);
      setStatus(`Auditioning Shot ${idx + 1} Audio Description (${cue.ttsVoice}, 24 kHz).`);
      return cue;
    }

    if (!state.ready.stage3) return null;
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    state.busy.stage3 = true;
    syncControls();
    try {
      setStatus(
        `Stage 3 · Synthesizing Shot ${idx + 1} narration with KittenTTS (${state.voice})…`,
      );
      const res = await synthesizeCueAt(idx, { myRun, mySrc, d3 });
      if (!res) return null;
      await yieldToMain();
      rebuildStitchedTrackIfReady();
      renderFilmstrip();
      renderCueCards();
      drawTimelineCanvas();
      seekToTime(cue.startSec);
      playPcmCue(cue.pcm, idx);
      setStatus(
        `Shot ${idx + 1} narrated by ${cue.ttsVoice} (${cue.ttsDurationSec.toFixed(2)}s, RMS ${
          cue.ttsRms.toFixed(3)
        }, ${cue.ttsMs} ms).`,
        "ok",
      );
      return res;
    } catch (err) {
      if (myRun !== state.runSeq || isDisposedError(err)) return null;
      setStatus(`Stage 3 KittenTTS synthesis failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.stage3 = false;
        syncControls();
      }
    }
  }

  async function runStage3NarrateAll() {
    if (state.hasInputError || state.readingFile || !state.ready.stage3 || !state.cues.length) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    state.busy.stage3 = true;
    syncControls();
    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      const t0 = performance.now();
      let synthCount = 0;
      for (let i = 0; i < state.cues.length; i++) {
        if (isStale() || d3 !== clients.stage3.disposeSeq) return null;
        if (!String(state.cues[i].text || "").trim()) continue;
        setStatus(
          `Stage 3 · KittenTTS (${state.voice}) narrating Shot ${i + 1}/${state.cues.length}…`,
        );
        setBatchProgress(i, state.cues.length);
        await synthesizeCueAt(i, { myRun, mySrc, d3 });
        synthCount += 1;
        await yieldToMain();
      }
      if (isStale()) return null;
      state.timings.stage3Ms = Math.round(performance.now() - t0);
      setBatchProgress(0, 0);
      const stitched = rebuildStitchedTrackIfReady();
      renderFilmstrip();
      renderCueCards();
      drawTimelineCanvas();
      setStatus(
        `Stage 3 KittenTTS (${state.voice}) synthesized ${synthCount} cues in ${state.timings.stage3Ms} ms — stitched ${
          stitched?.durationSec.toFixed(1) ?? "0.0"
        }s 24 kHz WAV track (RMS ${stitched?.rms.toFixed(3) ?? "0"}).`,
        "ok",
      );
      return { count: synthCount, ms: state.timings.stage3Ms, stitched };
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 3 KittenTTS synthesis failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.stage3 = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runFullPipeline() {
    if (state.hasInputError || state.readingFile || !state.ready.stage1 || anyBusy()) return null;
    state.busy.pipeline = true;
    syncControls();
    try {
      const s1 = await runStage1ShotDetection();
      if (!s1 || state.pageUnloading) return null;
      if (state.ready.stage2 && state.cues.length > 0) {
        const s2 = await runStage2CaptionAll();
        if (s2 && state.ready.stage3 && !state.pageUnloading) {
          await runStage3NarrateAll();
        }
      }
      return {
        shots: state.cues.length,
        captioned: state.cues.filter((c) => c.text).length,
        narrated: state.cues.filter((c) => c.pcm).length,
      };
    } finally {
      state.busy.pipeline = false;
      syncControls();
    }
  }

  // ── Loader & 3-Model Pack Lifecycle ────────────────────────────────────────

  function scheduleAutoRun() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(async () => {
      state.autoRunTimer = null;
      if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
      if (state.ready.stage1 && !state.sampledFrames.length) {
        await runStage1ShotDetection();
      }
      if (
        !state.packing &&
        !anyBusy() &&
        state.ready.stage2 &&
        state.cues.length > 0 &&
        state.cues.every((c) => !c.text)
      ) {
        await runStage2CaptionAll();
      }
      if (
        !state.packing &&
        !anyBusy() &&
        state.ready.stage3 &&
        state.cues.length > 0 &&
        state.cues.some((c) => c.text) &&
        state.cues.every((c) => !c.pcm)
      ) {
        await runStage3NarrateAll();
      }
    }, 80);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing || state.pendingAction) return;
    scheduleAutoRun();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = { stage1: s1ReleasedAt, stage2: s2ReleasedAt, stage3: s3ReleasedAt };
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const snap = loaders[id]?.getSnapshot?.();
        if (snap) {
          return (
            snap.state !== "released" &&
            !snap.isReleased &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady) &&
            !(performance.now() - releaseTimes[id] < 2000 && !snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map(([, label]) => label);
    if (!remaining.length) {
      return "All loaded models released from memory. Cached ONNX weights stay on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${remaining.join(" & ")} remain${
      remaining.length === 1 ? "s" : ""
    } ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;
    if (stageId === "stage3") s3ReleasedAt = now;

    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (anyBusy()) {
      state.runSeq += 1;
      state.busy.stage1 = false;
      state.busy.stage2 = false;
      state.busy.stage3 = false;
      state.busy.pipeline = false;
      setBatchProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    syncControls();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (anyBusy()) {
      state.runSeq += 1;
      state.busy.stage1 = false;
      state.busy.stage2 = false;
      state.busy.stage3 = false;
      state.busy.pipeline = false;
      setBatchProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · DINOv3 ViT-S/16",
    model: {
      modelId: "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
      runtime: DINOV3_RUNTIME,
      dtype: DINOV3_DTYPE,
      sizeMB: DINOV3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 DINOv3 released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · ViT-GPT2 Captioner",
    model: {
      modelId: "Xenova/vit-gpt2-image-captioning",
      runtime: CAPTION_RUNTIME,
      dtype: CAPTION_DTYPE,
      sizeMB: CAPTION_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 ViT-GPT2 released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · KittenTTS Nano 0.8",
    model: {
      modelId: "KittenML/kitten-tts-nano-0.8-int8",
      runtime: TTS_RUNTIME,
      dtype: TTS_DTYPE,
      sizeMB: TTS_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 KittenTTS released from memory"),
    onDispose: () => onStageDispose("stage3"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      if (!state.packing && snap?.isBusy) {
        const isTeardown = snap.operation === "releasing" || snap.operation === "clearing";
        if (!isTeardown) {
          const ratio = snap.progress?.ratio;
          if (ratio != null && Number.isFinite(ratio)) {
            setBatchProgress(Math.round(ratio * 100), 100);
          } else {
            batchProgress.hidden = false;
            batchProgress.removeAttribute("value");
          }
          setStatus(
            `${STAGE_LABELS[id]}: ${
              snap.operation === "initialising" ? "initialising" : "downloading"
            } locally…`,
          );
        }
      } else if (!state.packing && !anyBusy()) {
        setBatchProgress(0, 0);
      }
      syncControls();
    });
  }

  async function waitUntilSettled(target) {
    if (!target || target.getSnapshot?.().state !== "checking") return;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        unsub?.();
        resolve();
      }, 3000);
      const unsub = target.subscribe?.((s) => {
        if (s.state !== "checking") {
          clearTimeout(timer);
          unsub?.();
          resolve();
        }
      });
    });
  }

  async function executePendingAction(action) {
    if (!action || state.hasInputError || state.readingFile || anyBusy()) return;
    if (action === "pipeline") {
      await runFullPipeline();
      return;
    }
    if (action === "stage1") {
      await runStage1ShotDetection();
      return;
    }
    if (action === "stage2") {
      if (!state.cues.length && state.ready.stage1) {
        const s1 = await runStage1ShotDetection();
        if (!s1 || state.pageUnloading) return;
      }
      if (state.ready.stage2 && state.cues.length > 0) {
        await runStage2CaptionAll();
      }
      return;
    }
    if (action === "stage3") {
      if (!state.cues.length && state.ready.stage1) {
        const s1 = await runStage1ShotDetection();
        if (!s1 || state.pageUnloading) return;
      }
      const hasCaptions = state.cues.some((c) => String(c.text || "").trim().length > 0);
      if (!hasCaptions && state.ready.stage2 && state.cues.length > 0) {
        const s2 = await runStage2CaptionAll();
        if (!s2 || state.pageUnloading) return;
      }
      if (state.ready.stage3 && state.cues.some((c) => String(c.text || "").trim().length > 0)) {
        await runStage3NarrateAll();
      }
    }
  }

  async function ensureModelsAndRun(mode) {
    if (state.hasInputError || state.readingFile || anyBusy() || state.packing) return;

    if (mode === "stage1") {
      if (state.ready.stage1) {
        await runStage1ShotDetection();
        return;
      }
      if (loaders.stage1?.triggerPrimaryAction) {
        await waitUntilSettled(loaders.stage1);
        if (state.ready.stage1) {
          await runStage1ShotDetection();
          return;
        }
        state.pendingAction = "stage1";
        setStatus(
          `Downloading Stage 1 · DINOv3 Shot-Cut Detector (~${Math.round(DINOV3_SIZE_MB)} MB)…`,
        );
        syncControls();
        await loaders.stage1.triggerPrimaryAction();
        if (state.ready.stage1 && state.pendingAction === "stage1") {
          state.pendingAction = null;
          await executePendingAction("stage1");
        }
      }
      return;
    }

    if (mode === "stage2") {
      if (state.ready.stage2 && state.cues.length > 0) {
        await runStage2CaptionAll();
        return;
      }
      if (state.cues.length > 0 && loaders.stage2?.triggerPrimaryAction) {
        await waitUntilSettled(loaders.stage2);
        if (state.ready.stage2) {
          await runStage2CaptionAll();
          return;
        }
        state.pendingAction = "stage2";
        setStatus(
          `Downloading Stage 2 · ViT-GPT2 Scene Captioner (~${Math.round(CAPTION_SIZE_MB)} MB)…`,
        );
        syncControls();
        await loaders.stage2.triggerPrimaryAction();
        if (state.ready.stage2 && state.pendingAction === "stage2") {
          state.pendingAction = null;
          await executePendingAction("stage2");
        }
        return;
      }
    }

    if (mode === "stage3") {
      const hasCaptions = state.cues.some((c) => String(c.text || "").trim().length > 0);
      if (state.ready.stage3 && hasCaptions) {
        await runStage3NarrateAll();
        return;
      }
      if (hasCaptions && loaders.stage3?.triggerPrimaryAction) {
        await waitUntilSettled(loaders.stage3);
        if (state.ready.stage3) {
          await runStage3NarrateAll();
          return;
        }
        state.pendingAction = "stage3";
        setStatus(
          `Downloading Stage 3 · KittenTTS Nano 0.8 (~${Math.round(TTS_SIZE_MB)} MB)…`,
        );
        syncControls();
        await loaders.stage3.triggerPrimaryAction();
        if (state.ready.stage3 && state.pendingAction === "stage3") {
          state.pendingAction = null;
          await executePendingAction("stage3");
        }
        return;
      }
    }

    const allReady = state.ready.stage1 && state.ready.stage2 && state.ready.stage3;
    if (allReady) {
      await executePendingAction(mode);
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      await waitUntilSettled(packBar);
      if (state.ready.stage1 && state.ready.stage2 && state.ready.stage3) {
        await executePendingAction(mode);
        return;
      }
      state.pendingAction = mode;
      setStatus(
        `Downloading local narration models (~${
          Math.round(TOTAL_PACK_SIZE_MB)
        } MB, cached locally for offline reuse)…`,
      );
      syncControls();
      await packBar.triggerPrimaryAction();
    }
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2, loaders.stage3],
      title: `Video Narrator Local Models (~${TOTAL_PACK_SIZE_MB} MB)`,
      description:
        "Downloads and initialises scene cut detection (21.9 MB), scene captioning (~250 MB), and voice narration (27.7 MB) in isolated workers.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) {
          packTeardownSeen = true;
        } else {
          if (packSnap.progress?.percent != null) {
            setBatchProgress(packSnap.progress.percent, 100);
          } else {
            batchProgress.hidden = false;
            batchProgress.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Preparing local narration models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setBatchProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          state.pendingAction = null;
          return;
        }
        const pSnap = packBar?.getSnapshot?.();
        if (pSnap?.state === "ready") {
          const pending = state.pendingAction;
          state.pendingAction = null;
          queueMicrotask(() => {
            if (!state.packing && !state.hasInputError && !state.readingFile && !anyBusy()) {
              if (pending) void executePendingAction(pending);
              else scheduleAutoRun();
            }
          });
        } else {
          state.pendingAction = null;
        }
      }
    });
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  sampleRow.replaceChildren(
    ...SAMPLE_REELS.map((r) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "vn-sample-btn",
          "data-reel-id": r.id,
          "aria-pressed": String(r.id === state.reelId),
        },
        el("strong", { textContent: r.label }),
        el("span", { class: "vn-sample-sub", textContent: r.badge }),
      );
      btn.addEventListener("click", () => void selectSampleReel(r.id));
      return btn;
    }),
  );

  intervalSelect.addEventListener("change", () => {
    state.sampleIntervalSec = clampNumber(intervalSelect.value, 0.5, 4.0, 1.0);
    syncControls();
  });

  runPipelineBtn.addEventListener("click", () => void ensureModelsAndRun("pipeline"));
  detectShotsBtn.addEventListener("click", () => void ensureModelsAndRun("stage1"));
  captionAllBtn.addEventListener("click", () => void ensureModelsAndRun("stage2"));
  narrateAllBtn.addEventListener("click", () => void ensureModelsAndRun("stage3"));

  playBtn.addEventListener("click", () => {
    if (state.playing) stopPlayback({ resetToStart: false });
    else startPlayback();
  });
  stopBtn.addEventListener("click", () => stopPlayback({ resetToStart: true }));

  narrateToggle.addEventListener("change", () => {
    state.narrateEnabled = Boolean(narrateToggle.checked);
    if (!state.narrateEnabled) stopVoicePlayback();
  });
  ambientToggle.addEventListener("change", () => {
    state.ambientEnabled = Boolean(ambientToggle.checked);
    if (!state.ambientEnabled) stopAmbientBed();
    else if (state.playing && state.sourceKind === "reel") startAmbientBed();
  });

  thresholdRange.addEventListener("input", () => {
    state.cutThreshold = clampNumber(
      thresholdRange.value,
      MIN_CUT_THRESHOLD,
      MAX_CUT_THRESHOLD,
      DEFAULT_CUT_THRESHOLD,
    );
    if (state.sampledFrames.length > 0) {
      applyCutThresholdFromCache();
    } else {
      drawTimelineCanvas();
      syncControls();
    }
  });

  duckingRange.addEventListener("input", () => {
    state.duckingPct = clampNumber(duckingRange.value, 0, 100, 75);
    applyLiveDucking(state.playheadSec);
    syncControls();
  });

  voiceSelect.addEventListener("change", () => {
    state.voice = voiceSelect.value || "Bella";
    for (const c of state.cues) {
      if (c.ttsVoice && c.ttsVoice !== state.voice) c.audioStale = true;
    }
    syncControls();
  });

  speedRange.addEventListener("input", () => {
    state.speed = clampNumber(speedRange.value, 0.7, 1.4, 1.0);
    for (const c of state.cues) {
      if (c.pcm) c.audioStale = true;
    }
    syncControls();
  });

  maxTokRange.addEventListener("input", () => {
    state.maxTokens = Math.round(clampNumber(maxTokRange.value, 12, 40, 24));
    syncControls();
  });

  stitchWavBtn.addEventListener("click", () => {
    const stitched = rebuildStitchedTrackIfReady();
    if (!stitched) return;
    triggerBlobDownload("video-narrator-audio-descriptions.wav", stitched.wavBytes, "audio/wav");
    setStatus(
      `Stitched & downloaded 24 kHz Audio Description WAV (${
        stitched.durationSec.toFixed(1)
      }s, RMS ${stitched.rms.toFixed(3)}).`,
      "ok",
    );
  });

  // Scroll-snap state sync on the horizontal shot filmstrip (modern-web-guidance)
  filmstripEl.addEventListener("scrollsnapchange", (e) => {
    const slot = e?.snapTargetInline;
    if (!slot || slot.dataset?.shotIndex == null) return;
    const idx = Number(slot.dataset.shotIndex);
    if (Number.isInteger(idx) && state.cues[idx] && !state.playing) {
      state.activeShotIndex = idx;
      highlightActiveShotNodes();
      updateActiveCueOverlay(state.cues[idx].startSec);
    }
  });

  // Timeline canvas scrubbing + keyboard accessibility
  let scrubbing = false;
  function clientXToTime(clientX) {
    const rect = timelineCanvas.getBoundingClientRect();
    const geom = computeTimelineGeometry(rect.width || 620, rect.height || 106);
    const ratio = clampNumber(
      (clientX - rect.left - geom.plotX) / Math.max(1, geom.plotW),
      0,
      1,
      0,
    );
    return ratio * state.durationSec;
  }

  timelineCanvas.addEventListener("pointerdown", (e) => {
    if (state.hasInputError || state.readingFile) return;
    scrubbing = true;
    timelineCanvas.setPointerCapture?.(e.pointerId);
    seekToTime(clientXToTime(e.clientX));
  });
  timelineCanvas.addEventListener("pointermove", (e) => {
    if (!scrubbing) return;
    seekToTime(clientXToTime(e.clientX));
  });
  const endScrub = () => {
    scrubbing = false;
  };
  timelineCanvas.addEventListener("pointerup", endScrub);
  timelineCanvas.addEventListener("pointercancel", endScrub);

  timelineCanvas.addEventListener("keydown", (e) => {
    if (state.hasInputError || state.readingFile) return;
    if (e.key === " ") {
      e.preventDefault();
      playBtn.click();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekToTime(state.playheadSec - 0.5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekToTime(state.playheadSec + 0.5);
    }
  });

  // Live Webcam Clip Recording via createCamGuard (explicit user click only)
  camBtn.addEventListener("click", async () => {
    if (camGuard.active) {
      camGuard.stop();
      camBadge.hidden = true;
      return;
    }
    try {
      clearInputError(state);
      stopPlayback({ resetToStart: true });
      stageVideo.hidden = false;
      reelCanvas.hidden = true;
      setStatus("Requesting camera permission (runs 100% locally — 0 bytes uploaded)…");
      await camGuard.start({
        videoEl: stageVideo,
        durationSec: 6,
        onStateChange: syncControls,
        onTick: (remain) => {
          camBadge.hidden = false;
          camBadge.textContent = `REC ${Math.ceil(remain)}s`;
        },
        onComplete: async (blob, mime) => {
          camBadge.hidden = true;
          if (state.pageUnloading) return;
          if (!blob || blob.size === 0) {
            setStatus("Webcam stopped with empty clip.", "err");
            renderViewportAt(state.playheadSec);
            return;
          }
          await handleFiles([
            new File([blob], `webcam-clip-${Date.now()}.webm`, { type: mime || "video/webm" }),
          ]);
        },
        onFrameBurst: async (frames, dur) => {
          camBadge.hidden = true;
          if (state.pageUnloading || !frames.length) {
            renderViewportAt(state.playheadSec);
            return;
          }
          const loaded = await Promise.all(
            frames.map(async (f) => ({ ...f, img: await loadImage(f.dataUrl) })),
          );
          state.sourceVersion += 1;
          state.sourceKind = "burst";
          state.sourceTitle = `Webcam Burst (${loaded.length} frames)`;
          state.burstFrames = loaded;
          state.durationSec = Math.max(2, Math.round(dur * 10) / 10);
          state.playheadSec = 0;
          resetAnalysisForNewSource();
          updateCreditBar();
          setStatus(`Captured ${loaded.length} local webcam frames (${state.durationSec}s).`, "ok");
          renderAll();
          if (state.ready.stage1 && !state.packing) scheduleAutoRun();
        },
      });
      if (camGuard.recording) {
        setStatus("Recording 6-second webcam clip locally — click Stop Webcam Clip anytime.");
      }
    } catch (err) {
      camBadge.hidden = true;
      renderViewportAt(state.playheadSec);
      const msg = err?.name === "NotAllowedError"
        ? "Camera permission denied. Use a bundled multi-shot reel or upload a local video file."
        : err?.name === "NotFoundError"
        ? "No camera detected. Use a bundled multi-shot reel or upload a local video file."
        : `Webcam capture failed: ${String(err?.message || err)}`;
      setStatus(msg, "err");
      syncControls();
    }
  });

  // File upload, drag-drop (NO stopPropagation; capture-phase cleanup), paste, launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  videoFileInput.addEventListener("change", () => {
    clearDropHover();
    const files = Array.from(videoFileInput.files || []);
    if (files.length) void handleFiles(files);
    else videoFileInput.value = "";
  });

  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes?.("Files")) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types?.includes?.("Files")) return;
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
    if (state.readingFile) return;
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    void handleFiles(files);
  });

  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented || state.readingFile) return;
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT" ||
        active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const directFiles = Array.from(e.clipboardData?.files || []).filter(Boolean);
    const itemFiles = directFiles.length ? directFiles : Array.from(e.clipboardData?.items || [])
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile?.())
      .filter(Boolean);
    if (itemFiles.length > 0) {
      e.preventDefault();
      void handleFiles(itemFiles);
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleFiles(files);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  // Real Accessibility Exports (.vtt, .md, .csv, .json, .wav)
  function buildExport(kind) {
    if (kind === "vtt") {
      return {
        filename: "video-narrator-descriptions.vtt",
        mime: "text/vtt;charset=utf-8",
        content: formatWebVtt(state.cues, {
          headerNote: `${state.sourceTitle} — Video Narrator Audio Descriptions`,
        }),
      };
    }
    if (kind === "md") {
      return {
        filename: "video-narrator-storyboard.md",
        mime: "text/markdown;charset=utf-8",
        content: formatAltTextMarkdown(state.cues, {
          sourceTitle: state.sourceTitle,
          durationSec: state.durationSec,
          cutThreshold: state.cutThreshold,
          voice: state.voice,
        }),
      };
    }
    if (kind === "csv") {
      return {
        filename: "video-narrator-shots.csv",
        mime: "text/csv;charset=utf-8",
        content: formatStoryboardCsv(state.cues, { voice: state.voice }),
      };
    }
    return {
      filename: "video-narrator-session.json",
      mime: "application/json;charset=utf-8",
      content: formatSessionJson({
        sourceTitle: state.sourceTitle,
        sourceKind: state.sourceKind,
        reelId: state.sourceKind === "reel" ? state.reelId : null,
        durationSec: state.durationSec,
        sampleIntervalSec: state.sampleIntervalSec,
        cutThreshold: state.cutThreshold,
        voice: state.voice,
        speed: state.speed,
        duckingPct: state.duckingPct,
        shotStats: state.shotStats,
        cues: state.cues,
        timings: state.timings,
      }),
    };
  }

  dlVttBtn.addEventListener("click", () => {
    const exp = buildExport("vtt");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus(`Downloaded WebVTT Audio Descriptions (${state.cues.length} cues).`, "ok");
  });
  copyVttBtn.addEventListener("click", async () => {
    const exp = buildExport("vtt");
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(exp.content);
      setStatus("Copied WebVTT Audio Descriptions (.vtt) to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });
  dlMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus("Downloaded Accessible Markdown Alt-Text Storyboard (.md).", "ok");
  });
  dlCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus("Downloaded OWASP-safe Shot Report (.csv).", "ok");
  });
  dlJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus("Downloaded Video Narrator Session JSON (.json).", "ok");
  });
  dlWavBtn.addEventListener("click", () => {
    if (!state.stitchedTrack) return;
    triggerBlobDownload(
      "video-narrator-audio-descriptions.wav",
      state.stitchedTrack.wavBytes,
      "audio/wav",
    );
    setStatus("Downloaded stitched 24 kHz Audio Description WAV track.", "ok");
  });

  // Resize & Color-Scheme Theme Sync
  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => drawTimelineCanvas())
    : null;
  resizeObserver?.observe(timelineCanvas);
  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => drawTimelineCanvas());

  // WebMCP Tool Registration
  const webMcp = registerVideoNarratorWebMcpTools({
    listKeyframes: () => ({
      sourceTitle: state.sourceTitle,
      sourceKind: state.sourceKind,
      durationSec: state.durationSec,
      cutThreshold: state.cutThreshold,
      ready: { ...state.ready },
      keyframes: state.cues.map((c, idx) => ({
        shotIndex: idx + 1,
        startSec: c.startSec,
        endSec: c.endSec,
        startVtt: formatVttTimestamp(c.startSec),
        endVtt: formatVttTimestamp(c.endSec),
        cutCosine: c.cutCosine,
        description: c.text,
        ttsVoice: c.ttsVoice,
        ttsDurationSec: c.ttsDurationSec,
      })),
    }),
    exportWebVtt: () => buildExport("vtt"),
    setCutThreshold: (threshold) => {
      state.cutThreshold = clampNumber(
        threshold,
        MIN_CUT_THRESHOLD,
        MAX_CUT_THRESHOLD,
        state.cutThreshold,
      );
      thresholdRange.value = String(state.cutThreshold);
      if (state.sampledFrames.length > 0) {
        applyCutThresholdFromCache();
      } else {
        drawTimelineCanvas();
        syncControls();
      }
      return {
        ok: true,
        cutThreshold: state.cutThreshold,
        shotCount: state.cues.length,
        cuts: state.cues.map((c, idx) => ({
          shotIndex: idx + 1,
          startSec: c.startSec,
          cutCosine: c.cutCosine,
        })),
      };
    },
  });

  // Deterministic Cleanup on pagehide
  window.addEventListener("pagehide", () => {
    state.pageUnloading = true;
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    stopPlayback({ resetToStart: false });
    camGuard.destroy();
    webMcp.cleanup();
    resizeObserver?.disconnect();
    if (audioCtx) {
      try {
        void audioCtx.close();
      } catch {
        // Ignore close errors.
      }
      audioCtx = null;
    }
    for (const url of [...pendingBlobUrls]) revokeUrl(url);
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
  });

  // Boot default bundled reel (Everyday Living & Outdoors, 12s, 4 shots)
  void selectSampleReel(SAMPLE_REELS[0].id);

  return {
    state,
    clients,
    loaders,
    packBar,
    camGuard,
    selectSampleReel,
    handleFiles,
    runStage1ShotDetection,
    runStage2CaptionAll,
    runStage3NarrateAll,
    runFullPipeline,
    buildExport,
  };
}
