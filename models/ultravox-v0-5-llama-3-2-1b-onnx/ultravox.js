// Front-end lifecycle-safe worker clients (Ultravox v0.5 1B WebGPU+WASM + reused Silero VAD CPU WASM),
// ledgered clip loader, upload gate + decoder, user-initiated mic recorder, drop zone, tracked Blob
// downloads, pure-DOM builder, and theme-token Canvas 2D renderers (waveform, 128-mel spectrogram,
// projected audio-frame strip) for models/ultravox-v0-5-llama-3-2-1b-onnx/.
//
// Invariants: no HTML string sinks (createElement / textContent / replaceChildren only), zero raw hex
// colours (canvas colours are read from public/styles.css custom properties), dispose() rejects every
// pending op with err.isDisposed = true so Release never flashes .status.err, worker-identity guards so
// late messages from a terminated worker never corrupt state, and every long main-thread loop yields.

import {
  computeWaveformEnvelope,
  createSpectrogramPlan,
  fillSpectrogramColumns,
  finalizeSpectrogram,
  isRiffWave,
  LEDGERED_CLIPS,
  MAX_CLIP_DURATION_SEC,
  MEL_N_MELS,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  SILERO_DTYPE,
  SILERO_SIZE_MB,
  SIZE_MB_Q4F16,
  speedResample,
  validateAudioUpload,
} from "./ultravox-core.mjs";

const ULTRAVOX_WORKER_URL = new URL("./worker.js", import.meta.url);
const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.cancelled === true));
}

export function formatDisposeStatus(name, reason = "", siblingText = "") {
  const r = String(reason || "").toLowerCase();
  if (r.includes("failed") || r.includes("error")) return null;
  const suffix = siblingText ? ` ${siblingText}` : "";
  if (r.includes("clear") || r.includes("cache")) return `${name} unloaded and cached files cleared.${suffix}`;
  return `${name} released from memory — weights stay cached on this device for instant reload.${suffix}`;
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. Ultravox v0.5 Llama-3.2-1B worker client ───────────────────────────────

export class UltravoxEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "webgpu + wasm audio_encoder";
    this.dtype = "q8/q4f16/q4f16";
    this.sizeMB = SIZE_MB_Q4F16;
    this.adapter = "";
    this.hasF16 = true;
    this.sessions = [];
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB, adapter: this.adapter, hasF16: this.hasF16, sessions: this.sessions };
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(ULTRAVOX_WORKER_URL)
      : new Worker(ULTRAVOX_WORKER_URL, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || "Ultravox worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => onFatal(new Error("Ultravox worker sent an unreadable message")));
    this.worker = worker;
    return worker;
  }

  _teardown(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // worker already closing
        }
      }
      try {
        w.terminate();
      } catch {
        // already terminated
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of waiters) lw.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready": {
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) break;
        this.ready = true;
        this._activeLoadId = null;
        this.device = msg.device || this.device;
        this.dtype = msg.dtype || this.dtype;
        this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this.adapter = msg.adapter || "";
        this.hasF16 = msg.hasF16 ?? true;
        this.sessions = Array.isArray(msg.sessions) ? msg.sessions : [];
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(this._info());
        break;
      }
      case "prefill":
        this._pending.get(msg.id)?.onPrefill?.(msg);
        break;
      case "token":
        this._pending.get(msg.id)?.onToken?.(msg);
        break;
      case "audio-cache-cleared": {
        const job = this._pending.get(msg.id);
        if (job) {
          this._pending.delete(msg.id);
          job.resolve(msg);
        }
        break;
      }
      case "result": {
        const job = this._pending.get(msg.id);
        if (!job) break;
        this._pending.delete(msg.id);
        job.resolve(msg);
        break;
      }
      case "error": {
        const err = new Error(msg.message || "Ultravox worker error");
        if (msg.cancelled) err.cancelled = true;
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) break;
          this._pending.delete(msg.id);
          job.reject(err);
        } else if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        } else {
          this._teardown(err);
        }
        break;
      }
      default:
        break;
    }
  }

  /** Coalesced load(): WebGPU adapter probe → resumable prefetch → split-EP UltravoxModel. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1) {
        const loadId = ++this._loadId;
        this._activeLoadId = loadId;
        worker.postMessage({ type: "load", loadId });
      }
    });
  }

  /** Stream one audio-grounded turn. The worker serialises runs FIFO; audio_features are cached per clipKey. */
  reason({ pcm, messages, clipKey, maxNewTokens = 128, temperature = 0, repetitionPenalty = 1.08 }, { onPrefill = null, onToken = null } = {}) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("Ultravox v0.5 1B is not initialised yet."));
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const promise = new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, onPrefill, onToken });
      try {
        this.worker.postMessage(
          { type: "reason", id, pcm: copy, messages, clipKey, maxNewTokens, temperature, repetitionPenalty },
          [copy.buffer],
        );
      } catch (err) {
        this._pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
    promise.runId = id;
    return promise;
  }

  stop(id = null) {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "stop", id });
    } catch {
      // ignore
    }
  }

  /** Drop cached audio_features so the next turn re-runs the WASM audio encoder (cold benchmark). */
  clearAudioCache() {
    if (!this.worker || !this.ready) return Promise.resolve({ cleared: 0 });
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "clear-audio-cache", id });
    });
  }

  dispose(reason = "Ultravox v0.5 1B released from memory") {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Silero VAD v5 Stage 1 client (../silero-vad/worker.js, zero duplicated weights) ──

export class SileroVadStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm (onnxruntime-web)";
    this.dtype = SILERO_DTYPE;
    this.sizeMB = SILERO_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SILERO_VAD_WORKER_URL)
      : new Worker(SILERO_VAD_WORKER_URL, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || "Silero VAD worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => onFatal(new Error("Silero VAD worker sent an unreadable message")));
    this.worker = worker;
    return worker;
  }

  _teardown(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch {
        // already terminated
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of waiters) lw.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pump() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || this.device;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
      this._pump();
    } else if (msg.type === "result") {
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const probs = msg.probs instanceof Float32Array ? msg.probs : new Float32Array(msg.probs || []);
      let nanCount = 0;
      for (let i = 0; i < probs.length; i++) if (!Number.isFinite(probs[i])) nanCount++;
      job.resolve({
        probs,
        frameSec: msg.frameSec ?? 512 / SAMPLE_RATE,
        segments: Array.isArray(msg.segments) ? msg.segments : [],
        ms: msg.ms ?? 0,
        durationS: msg.durationS ?? 0,
        speechRatio: msg.speechRatio ?? 0,
        nanCount,
        device: msg.device || this.device,
      });
      this._pump();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Silero VAD worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pump();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardown(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  detect(pcm, opts = { threshold: 0.5, minSpeechMs: 200, minSilenceMs: 250, speechPadMs: 60 }) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("Silero VAD Stage 1 is not initialised yet."));
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { type: "run", id, pcm: copy, opts }, transfer: [copy.buffer], resolve, reject });
      this._pump();
    });
  }

  /** ../silero-vad/worker.js has no dispose message; terminate() frees its WASM heap. */
  dispose(reason = "Silero VAD Stage 1 released from memory") {
    this._teardown(makeDisposedError(reason));
  }
}

// ── 3. Clip loading, upload gate + decoding, drop zone, mic recorder ──────────

const rawClipCache = new Map();

export function resolveClipUrl(clipId) {
  const clip = LEDGERED_CLIPS[clipId];
  if (!clip) throw new Error(`Unknown clip "${clipId}".`);
  return new URL(clip.path, import.meta.url).href;
}

export async function fetchClipPcm(clipId) {
  if (rawClipCache.has(clipId)) return rawClipCache.get(clipId).slice();
  const res = await fetch(resolveClipUrl(clipId));
  if (!res.ok) throw new Error(`Audio fixture fetch failed (HTTP ${res.status}).`);
  const pcm = parseWavToMono16k(await res.arrayBuffer());
  rawClipCache.set(clipId, pcm);
  return pcm.slice();
}

export async function loadPresetPcm(preset) {
  if (!preset) throw new Error("Unknown preset.");
  const raw = await fetchClipPcm(preset.clipId);
  return preset.speed && Math.abs(preset.speed - 1) > 1e-3 ? speedResample(raw, preset.speed) : raw;
}

export async function decodeAudioFile(file) {
  if (!file) throw new Error("Choose an audio file first.");
  const head = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  validateAudioUpload({ name: file.name || "", size: file.size, type: file.type || "", bytes: head });
  return decodeAudioBlob(file);
}

export async function decodeAudioBlob(blob) {
  const ab = await blob.arrayBuffer();
  if (ab.byteLength < 12) throw new Error("Unsupported or empty audio — record or upload a longer clip.");
  const maxSamples = Math.round(MAX_CLIP_DURATION_SEC * SAMPLE_RATE);
  if (isRiffWave(new Uint8Array(ab, 0, 12))) {
    const pcm = parseWavToMono16k(ab);
    return pcm.length > maxSamples ? pcm.slice(0, maxSamples) : pcm;
  }
  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) throw new Error("Web Audio API unavailable — upload an uncompressed PCM WAV file.");
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const sec = Math.min(decoded.duration || 0, MAX_CLIP_DURATION_SEC);
    if (sec <= 0) throw new Error("Audio decoded to 0 seconds.");
    const Offline = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
    if (Offline) {
      const offline = new Offline(1, Math.max(1, Math.ceil(sec * SAMPLE_RATE)), SAMPLE_RATE);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      return (await offline.startRendering()).getChannelData(0).slice();
    }
    const nCh = Math.max(1, decoded.numberOfChannels || 1);
    const len = Math.min(decoded.length, Math.ceil(sec * decoded.sampleRate));
    const mono = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const d = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += d[i] / nCh;
    }
    return resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
  } catch (err) {
    throw new Error(`Unsupported or corrupted audio (${err?.message || "decodeAudioData failed"}). Upload WAV, MP3, OGG, FLAC, M4A or WebM.`);
  } finally {
    try {
      await ctx.close();
    } catch {
      // ignore
    }
  }
}

export function bindDropZone(zoneEl, onFiles) {
  if (!zoneEl) return () => {};
  let depth = 0;
  const enter = (e) => {
    e.preventDefault();
    depth += 1;
    zoneEl.classList.add("is-drag");
  };
  const over = (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  };
  const leave = (e) => {
    e.preventDefault();
    depth = Math.max(0, depth - 1);
    if (!depth) zoneEl.classList.remove("is-drag");
  };
  const drop = (e) => {
    e.preventDefault();
    depth = 0;
    zoneEl.classList.remove("is-drag");
    if (e.dataTransfer?.files?.length) onFiles(e.dataTransfer.files);
  };
  zoneEl.addEventListener("dragenter", enter);
  zoneEl.addEventListener("dragover", over);
  zoneEl.addEventListener("dragleave", leave);
  zoneEl.addEventListener("drop", drop);
  return () => {
    zoneEl.removeEventListener("dragenter", enter);
    zoneEl.removeEventListener("dragover", over);
    zoneEl.removeEventListener("dragleave", leave);
    zoneEl.removeEventListener("drop", drop);
  };
}

/** User-initiated mic capture: bounded duration, tick countdown, deterministic track cleanup. */
export function createMicRecorder({ maxDurationSec = 15, mediaDevices = null, MediaRecorderCtor = null, decodeAudio = null } = {}) {
  let stream = null;
  let recorder = null;
  let chunks = [];
  let timer = null;
  let tick = null;
  let startedAt = 0;
  let recording = false;
  let pending = false;
  let aborted = false;
  const stopTracks = (s) => {
    for (const t of s?.getTracks?.() || []) {
      try {
        t.stop();
      } catch {
        // ignore
      }
    }
  };
  const clearTimers = () => {
    if (timer) clearTimeout(timer);
    if (tick) clearInterval(tick);
    timer = null;
    tick = null;
  };
  return {
    get isRecording() {
      return recording;
    },
    get isPending() {
      return pending;
    },
    async start({ onTick, onFinish, onError } = {}) {
      if (recording || pending) return false;
      const md = mediaDevices || globalThis.navigator?.mediaDevices;
      const MR = MediaRecorderCtor || globalThis.MediaRecorder;
      if (!md?.getUserMedia || !MR) throw new Error("Live microphone capture is not supported in this browser.");
      aborted = false;
      pending = true;
      try {
        const s = await md.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
        if (aborted) {
          stopTracks(s);
          pending = false;
          return false;
        }
        stream = s;
        chunks = [];
        const mr = new MR(s);
        recorder = mr;
        recording = true;
        pending = false;
        startedAt = performance.now();
        mr.addEventListener("dataavailable", (ev) => {
          if (ev?.data && ev.data.size > 0) chunks.push(ev.data);
        });
        mr.addEventListener("stop", async () => {
          clearTimers();
          recording = false;
          const active = stream;
          stream = null;
          recorder = null;
          stopTracks(active);
          if (aborted) {
            pending = false;
            return;
          }
          if (!chunks.length) {
            pending = false;
            onFinish?.(null);
            return;
          }
          pending = true;
          try {
            const pcm = await (decodeAudio || decodeAudioBlob)(new Blob(chunks, { type: mr.mimeType || "audio/webm" }));
            pending = false;
            if (!aborted) onFinish?.(pcm);
          } catch (err) {
            pending = false;
            if (!aborted) onError?.(err);
          }
        });
        mr.start();
        tick = setInterval(() => onTick?.((performance.now() - startedAt) / 1000, maxDurationSec), 120);
        timer = setTimeout(() => {
          if (recorder && recorder.state === "recording") recorder.stop();
        }, maxDurationSec * 1000);
        return true;
      } catch (err) {
        pending = false;
        recording = false;
        stopTracks(stream);
        stream = null;
        recorder = null;
        throw err;
      }
    },
    async stop() {
      clearTimers();
      if (recorder && recorder.state === "recording") recorder.stop();
      else {
        recording = false;
        stopTracks(stream);
        stream = null;
      }
      return null;
    },
    abort() {
      aborted = true;
      clearTimers();
      recording = false;
      pending = false;
      if (recorder && recorder.state === "recording") {
        try {
          recorder.stop();
        } catch {
          // ignore
        }
      }
      stopTracks(stream);
      stream = null;
      recorder = null;
    },
  };
}

// ── 4. Object URLs + downloads ────────────────────────────────────────────────

const audioUrls = new Set();
const downloadUrls = new Set();

export function pcmToWavUrl(pcm, encode) {
  const url = URL.createObjectURL(new Blob([encode(pcm)], { type: "audio/wav" }));
  audioUrls.add(url);
  return url;
}

export function revokeAudioUrl(url) {
  if (!url) return;
  audioUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch {
    // ignore
  }
}

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
  downloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.hidden = true;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    downloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  }, 4000);
}

export function revokePendingDownloads() {
  for (const set of [downloadUrls, audioUrls]) {
    for (const url of [...set]) {
      set.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
  }
}

// ── 5. Pure-DOM builder ───────────────────────────────────────────────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    else if (k.startsWith("aria-") || k === "role" || k === "scope" || k === "type" || k === "title") node.setAttribute(k, String(v));
    else if (k in node) node[k] = v;
    else node.setAttribute(k, String(v));
  }
  for (const ch of children) {
    if (ch == null || ch === false) continue;
    node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

export function renderBars(container, rows, { emptyText = "Run a turn to populate this chart." } = {}) {
  if (!container) return;
  if (!rows?.length) {
    container.replaceChildren(el("p", { className: "muted uvx-note", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const r of rows) {
    const fill = el("span", { className: `uvx-bar-fill ${r.tone ? `is-${r.tone}` : ""}` });
    fill.style.inlineSize = `${Math.max(0, Math.min(100, (r.ratio || 0) * 100)).toFixed(1)}%`;
    frag.append(
      el(
        "div",
        { className: "uvx-bar-row" },
        el("div", { className: "uvx-bar-head" }, el("span", { textContent: r.label }), el("strong", { className: "mono", textContent: r.value })),
        el("div", { className: "uvx-bar-track", role: "presentation" }, fill),
      ),
    );
  }
  container.replaceChildren(frag);
}

// ── 6. Theme-token Canvas renderers (zero raw hex) ────────────────────────────

let probeCtx = null;
function tokenRgb(cssColor) {
  if (!probeCtx) {
    const c = document.createElement("canvas");
    c.width = 1;
    c.height = 1;
    probeCtx = c.getContext("2d", { willReadFrequently: true });
  }
  probeCtx.clearRect(0, 0, 1, 1);
  probeCtx.fillStyle = "rgb(0, 0, 0)";
  probeCtx.fillStyle = cssColor;
  probeCtx.fillRect(0, 0, 1, 1);
  const d = probeCtx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

export function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fb = "currentColor") => cs.getPropertyValue(name).trim() || fb;
  return {
    bg: pick("--bg-raised"),
    bgSubtle: pick("--bg-secondary"),
    ink: pick("--color"),
    muted: pick("--muted"),
    border: pick("--border"),
    accent: pick("--accent"),
    good: pick("--good"),
    bad: pick("--bad"),
    warn: pick("--warn"),
    fontMono: pick("--font-mono", "monospace"),
  };
}

function fitCanvas(canvas) {
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  const w = Math.max(240, Math.round(canvas.clientWidth || canvas.width || 640));
  const h = Math.max(60, Math.round(canvas.clientHeight || canvas.height || 140));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Waveform envelope with optional VAD speech bands and caption. */
export function drawWaveform(canvas, pcm, { segments = [], caption = "" } = {}) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const t = readTheme();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  const dur = pcm?.length ? pcm.length / SAMPLE_RATE : 0;
  if (dur > 0 && segments?.length) {
    ctx.fillStyle = t.good;
    ctx.globalAlpha = 0.16;
    for (const s of segments) {
      const x0 = (Math.max(0, s.start) / dur) * w;
      const x1 = (Math.min(dur, s.end) / dur) * w;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
    }
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();
  if (!pcm?.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.fontMono}`;
    ctx.fillText("Load a clip to draw its 16 kHz waveform", 12, h / 2 - 8);
    return;
  }
  const env = computeWaveformEnvelope(pcm, Math.min(480, Math.floor(w)));
  const bw = w / env.buckets;
  ctx.fillStyle = t.accent;
  for (let i = 0; i < env.buckets; i++) {
    const y0 = h / 2 - Math.max(Math.abs(env.max[i]), 0.002) * (h * 0.46);
    const y1 = h / 2 + Math.max(Math.abs(env.min[i]), 0.002) * (h * 0.46);
    ctx.fillRect(i * bw, y0, Math.max(1, bw - 0.4), Math.max(1, y1 - y0));
  }
  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.fontMono}`;
  ctx.fillText(caption || `${dur.toFixed(2)} s · ${pcm.length.toLocaleString()} samples @ 16 kHz`, 8, 14);
}

/** Compute the 128-mel display spectrogram in slices, yielding to the main thread between slices. */
export async function computeSpectrogramAsync(pcm, { maxDisplayFrames = 240, sliceCols = 24, isStale = () => false } = {}) {
  const plan = createSpectrogramPlan(pcm, { maxDisplayFrames });
  for (let c = 0; c < plan.displayFrames; c += sliceCols) {
    fillSpectrogramColumns(plan, c, c + sliceCols);
    await yieldToMain();
    if (isStale()) return null;
  }
  return finalizeSpectrogram(plan);
}

/** Paint a normalised [128 x frames] mel spectrogram as an accent-on-paper ramp via ImageData. */
export function drawSpectrogram(canvas, spec) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const t = readTheme();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  if (!spec || !spec.frames) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.fontMono}`;
    ctx.fillText("128-bin Whisper log-mel spectrogram appears here", 12, h / 2);
    return;
  }
  const lo = tokenRgb(t.bg);
  const hi = tokenRgb(t.accent);
  const img = ctx.createImageData(spec.frames, MEL_N_MELS);
  for (let m = 0; m < MEL_N_MELS; m++) {
    const row = MEL_N_MELS - 1 - m;
    for (let f = 0; f < spec.frames; f++) {
      const v = spec.data[m * spec.frames + f];
      const k = v * v * (3 - 2 * v);
      const o = (row * spec.frames + f) * 4;
      img.data[o] = lo[0] + (hi[0] - lo[0]) * k;
      img.data[o + 1] = lo[1] + (hi[1] - lo[1]) * k;
      img.data[o + 2] = lo[2] + (hi[2] - lo[2]) * k;
      img.data[o + 3] = 255;
    }
  }
  const off = document.createElement("canvas");
  off.width = spec.frames;
  off.height = MEL_N_MELS;
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, h);
  ctx.fillStyle = t.ink;
  ctx.font = `11px ${t.fontMono}`;
  ctx.fillText(`[1, 128, ${spec.totalMelFrames}] mel frames → ${spec.frames} display cols`, 8, 14);
}

/** Per-frame L2 norm strip for the projected [1, N, 2048] audio_features tensor; zeroed frames in --bad. */
export function drawFrameStrip(canvas, frameNorms) {
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  const t = readTheme();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  const norms = Array.from(frameNorms || []);
  if (!norms.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.fontMono}`;
    ctx.fillText("Projected <|audio|> frame norms appear after the first turn", 12, h / 2);
    return;
  }
  const max = Math.max(1e-6, ...norms);
  const bw = w / norms.length;
  for (let i = 0; i < norms.length; i++) {
    const v = norms[i];
    const bh = v > 0 ? Math.max(2, (v / max) * (h - 18)) : h - 18;
    ctx.fillStyle = v > 0 ? t.accent : t.bad;
    ctx.globalAlpha = v > 0 ? 0.9 : 0.35;
    ctx.fillRect(i * bw + 0.5, h - bh, Math.max(1, bw - 1), bh);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.fontMono}`;
  ctx.fillText(`${norms.length} projected frames · max ‖x‖ ${max.toFixed(1)}`, 8, 12);
}
