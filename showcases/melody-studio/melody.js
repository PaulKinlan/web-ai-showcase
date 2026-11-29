// Interactive 3-model off-main-thread controller, Web Audio polyphonic synth, progressive Web MIDI
// bridge, live microphone CREPE tuner stream, and HiDPI Canvas 2D studio suite for
// /showcases/melody-studio/ ("Hum-to-MIDI & Practice Loop Studio").
//
// Chains THREE existing local model workers with ZERO duplicate weights (shared Cache Storage, ~26.3 MB):
//   Stage 1: ../../models/basic-pitch-transcription/worker.js (spotify/basic-pitch, ~0.3 MB fp32 WASM)
//   Stage 2: ../../models/pitch-detection/worker.js           (niobures/CREPE, ~2 MB fp32 WASM)
//   Stage 3: ../../models/music-genre-classification/worker.js
//            (onnx-community/Musical-genres-Classification-Hubert-V1-ONNX, ~24 MB q8 WASM)
//
// Zero DOM access at module top-level so Node unit tests can directly import and test all three
// FIFO worker clients, export snapshot helpers, and Web MIDI degradation logic without a browser.

import {
  attachCrepePitchBends,
  BASIC_PITCH_DTYPE,
  BASIC_PITCH_MODEL_ID,
  BASIC_PITCH_RUNTIME,
  BASIC_PITCH_SIZE_MB,
  BASIC_PITCH_SR,
  canvasPointToNoteSlot,
  clampNumber,
  computePianoRollBounds,
  CREPE_DTYPE,
  CREPE_MODEL_ID,
  CREPE_RUNTIME,
  CREPE_SIZE_MB,
  CREPE_SR,
  detectChordProgression,
  encodeStandardMidiFile,
  encodeWavPcm16,
  estimateKey,
  estimateTempo,
  EXTRACTION_PROFILES,
  extractPolyphonicNotes,
  formatAsciiTab,
  formatCents,
  formatNoteSheetCsv,
  formatNoteSheetJson,
  freqToMidiFloat,
  freqToPitchInfo,
  GENRE_DTYPE,
  GENRE_MODEL_ID,
  GENRE_RUNTIME,
  GENRE_SIZE_MB,
  GENRE_SR,
  getPresetById,
  getSynthVoiceById,
  GTZAN_GENRE_LABELS,
  GUITAR_STRINGS,
  hitTestPianoRollNote,
  matchSynthVoiceForGenre,
  MAX_CLIP_SECONDS,
  midiToFreq,
  midiToName,
  NOTE_NAMES_SHARP,
  notesToGuitarTab,
  parseStandardMidiHeader,
  QUANTIZE_GRIDS,
  renderNotesToPcm,
  resampleLinear,
  SCALE_DEFINITIONS,
  STUDIO_PRESETS,
  summarizeCrepeContour,
  SYNTH_VOICES,
  synthPresetAudio,
  TOTAL_CORE_SIZE_MB,
  transformNotes,
} from "./melody-core.mjs";

const BASIC_PITCH_WORKER_URL = new URL(
  "../../models/basic-pitch-transcription/worker.js",
  import.meta.url,
);
const CREPE_WORKER_URL = new URL("../../models/pitch-detection/worker.js", import.meta.url);
const GENRE_WORKER_URL = new URL(
  "../../models/music-genre-classification/worker.js",
  import.meta.url,
);

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.code === "DISPOSED");
}

function copyFloat32(input) {
  if (input instanceof Float32Array) return new Float32Array(input);
  return Float32Array.from(input || []);
}

// ── 1. Lifecycle-Safe FIFO-Serialized Local Worker Clients (3 Reused Workers) ───────────────────

export class BasicPitchStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(BASIC_PITCH_WORKER_URL)
      : new Worker(BASIC_PITCH_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Basic Pitch worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Basic Pitch worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    try {
      worker.terminate();
    } catch { /* ignore teardown errors */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          createDisposedError("Basic Pitch was released before this transcription started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        const audio = copyFloat32(next.audio);
        next.worker.postMessage({ type: "transcribe", id, audio }, [audio.buffer]);
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { device: this.device, modelId: BASIC_PITCH_MODEL_ID };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "roll") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve({
        note: msg.note instanceof Float32Array ? msg.note : new Float32Array(msg.note || 0),
        onset: msg.onset instanceof Float32Array ? msg.onset : new Float32Array(msg.onset || 0),
        frames: Number(msg.frames) || 0,
        keys: Number(msg.keys) || 88,
        midiLow: Number(msg.midiLow) || 21,
        frameSec: Number(msg.frameSec) || (43844 / BASIC_PITCH_SR / 172),
        ms: Number(msg.ms) || 0,
        device: this.device,
      });
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Basic Pitch transcription failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: BASIC_PITCH_MODEL_ID });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  transcribe(pcm22k) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Basic Pitch is not initialised yet."));
    }
    if (!pcm22k || !pcm22k.length) {
      return Promise.reject(new Error("Audio buffer is empty."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, audio: pcm22k, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = "Basic Pitch released from memory") {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w);
    this._rejectAll(createDisposedError(reason));
  }
}

export class CrepeStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm (onnxruntime-web)";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  isBusy() {
    return this._running || this._runQueue.length > 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(CREPE_WORKER_URL)
      : new Worker(CREPE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "CREPE worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("CREPE worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    try {
      worker.terminate();
    } catch { /* ignore teardown errors */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(createDisposedError("CREPE was released before this pitch pass started."));
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        const pcm = copyFloat32(next.pcm);
        if (next.kind === "stream") {
          next.worker.postMessage({ type: "stream-window", id, pcm }, [pcm.buffer]);
        } else {
          next.worker.postMessage({ type: "run", id, pcm, opts: next.opts || { hopMs: 16 } }, [
            pcm.buffer,
          ]);
        }
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm (onnxruntime-web)";
      const info = { device: this.device, modelId: CREPE_MODEL_ID };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve({
        f0: msg.f0 instanceof Float32Array ? msg.f0 : new Float32Array(msg.f0 || 0),
        conf: msg.conf instanceof Float32Array ? msg.conf : new Float32Array(msg.conf || 0),
        times: msg.times instanceof Float32Array ? msg.times : new Float32Array(msg.times || 0),
        activations: msg.activations instanceof Float32Array
          ? msg.activations
          : new Float32Array(msg.activations || 0),
        nFrames: Number(msg.nFrames) || 0,
        nBins: Number(msg.nBins) || 360,
        frameSec: Number(msg.frameSec) || 0.016,
        durationS: Number(msg.durationS) || 0,
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
      });
      this._drainRunQueue();
    } else if (msg.type === "stream") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve({
        f0: Number(msg.f0) || 0,
        conf: Number(msg.conf) || 0,
        activation: msg.activation instanceof Float32Array
          ? msg.activation
          : new Float32Array(msg.activation || 0),
        nBins: Number(msg.nBins) || 360,
      });
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "CREPE pitch detection failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: CREPE_MODEL_ID });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  traceClip(pcm16k, opts = { hopMs: 16 }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("CREPE is not initialised yet."));
    }
    if (!pcm16k || !pcm16k.length) {
      return Promise.reject(new Error("16 kHz audio buffer is empty."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ kind: "clip", worker, pcm: pcm16k, opts, resolve, reject });
      this._drainRunQueue();
    });
  }

  streamWindow(pcm16k) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("CREPE is not initialised yet."));
    }
    if (!pcm16k || pcm16k.length < 256) {
      return Promise.reject(new Error("Stream window too short."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ kind: "stream", worker, pcm: pcm16k, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = "CREPE released from memory") {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w);
    this._rejectAll(createDisposedError(reason));
  }
}

export class GenreStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(GENRE_WORKER_URL)
      : new Worker(GENRE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(
        new Error(e?.message || "DistilHuBERT Music Genre worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilHuBERT Music Genre worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    if (sendDispose) {
      try {
        worker.postMessage({ type: "dispose" });
      } catch { /* ignore */ }
    }
    try {
      worker.terminate();
    } catch { /* ignore teardown errors */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          createDisposedError("DistilHuBERT Genre was released before classification started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        const audio = copyFloat32(next.audio);
        next.worker.postMessage({ type: "run", id, audio, topK: next.topK ?? 10 }, [audio.buffer]);
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { device: this.device, modelId: GENRE_MODEL_ID };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve({
        labels: Array.isArray(msg.labels) ? msg.labels : [],
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
        durationS: Number(msg.durationS) || 0,
      });
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Music genre classification failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: GENRE_MODEL_ID });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  classify(pcm16k, topK = 10) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilHuBERT Music Genre is not initialised yet."));
    }
    if (!pcm16k || !pcm16k.length) {
      return Promise.reject(new Error("16 kHz audio buffer is empty."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, audio: pcm16k, topK, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = "DistilHuBERT Music Genre released from memory") {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w, { sendDispose: true });
    this._rejectAll(createDisposedError(reason));
  }
}

// ── 2. Progressive Web MIDI API Output Bridge (Honest Feature Detection) ────────────────────────

export class WebMidiBridge {
  constructor({ requestMIDIAccess = null } = {}) {
    this._requestFn = requestMIDIAccess;
    this.access = null;
    this.selectedOutputId = "";
    this.onChange = null;
  }

  isSupported() {
    if (typeof this._requestFn === "function") return true;
    return typeof navigator !== "undefined" && typeof navigator.requestMIDIAccess === "function";
  }

  async connect() {
    if (!this.isSupported()) {
      return {
        supported: false,
        connected: false,
        outputs: [],
        message:
          "Web MIDI API is not supported in this browser — Web Audio synth and .mid file export stay active.",
      };
    }
    const fn = this._requestFn || ((opts) => navigator.requestMIDIAccess(opts));
    this.access = await fn({ sysex: false });
    if (this.access) {
      this.access.onstatechange = () => this.onChange?.(this.listOutputs());
    }
    const outputs = this.listOutputs();
    if (outputs.length > 0 && !this.selectedOutputId) {
      this.selectedOutputId = outputs[0].id;
    }
    return {
      supported: true,
      connected: true,
      outputs,
      message: outputs.length > 0
        ? `Web MIDI ready (${outputs.length} output port${
          outputs.length === 1 ? "" : "s"
        } detected).`
        : "Web MIDI enabled (0 hardware/virtual outputs detected — connect a synth or DAW virtual bus, or export .mid).",
    };
  }

  listOutputs() {
    if (!this.access?.outputs) return [];
    const list = [];
    for (const out of this.access.outputs.values()) {
      list.push({
        id: out.id,
        name: out.name || "Unnamed MIDI Output",
        manufacturer: out.manufacturer || "",
        state: out.state || "connected",
      });
    }
    return list;
  }

  selectOutput(id) {
    this.selectedOutputId = String(id || "");
  }

  _getPort() {
    if (!this.access?.outputs || !this.selectedOutputId) return null;
    return this.access.outputs.get(this.selectedOutputId) || null;
  }

  sendNoteOn(midi, velocity = 96) {
    const port = this._getPort();
    if (!port) return false;
    const p = Math.max(0, Math.min(127, Math.round(midi)));
    const v = Math.max(1, Math.min(127, Math.round(velocity)));
    try {
      port.send([0x90, p, v]);
      return true;
    } catch {
      return false;
    }
  }

  sendNoteOff(midi) {
    const port = this._getPort();
    if (!port) return false;
    const p = Math.max(0, Math.min(127, Math.round(midi)));
    try {
      port.send([0x80, p, 0]);
      return true;
    } catch {
      return false;
    }
  }

  sendPitchBend(cents = 0) {
    const port = this._getPort();
    if (!port) return false;
    const raw14 = Math.max(
      0,
      Math.min(16383, Math.round(8192 + (clampNumber(cents, -200, 200, 0) / 200) * 8191)),
    );
    try {
      port.send([0xe0, raw14 & 0x7f, (raw14 >> 7) & 0x7f]);
      return true;
    } catch {
      return false;
    }
  }

  allNotesOff() {
    const port = this._getPort();
    if (!port) return;
    try {
      port.send([0xb0, 123, 0]);
      port.send([0xe0, 0x00, 0x40]);
    } catch { /* ignore */ }
  }
}

// ── 2b. Generation-Guarded Microphone Acquisition Helper (Zero Hot-Mic Leak) ────────────────────

export function createMicSessionGuard({ getUserMedia = null } = {}) {
  let gen = 0;
  let starting = false;

  const stopTracks = (stream) => {
    for (const track of stream?.getTracks?.() || []) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  };

  return {
    get gen() {
      return gen;
    },
    get starting() {
      return starting;
    },
    abort() {
      gen += 1;
      starting = false;
      return gen;
    },
    async acquire(constraints) {
      if (starting) {
        return { ok: false, reason: "already-starting", stream: null, gen };
      }
      const fn = getUserMedia ||
        (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
          ? (c) => navigator.mediaDevices.getUserMedia(c)
          : null);
      if (typeof fn !== "function") {
        throw new Error(
          "Microphone capture is unavailable in this browser or context (requires HTTPS/localhost).",
        );
      }
      starting = true;
      const myGen = ++gen;
      let stream = null;
      try {
        stream = await fn(constraints);
      } catch (err) {
        if (myGen === gen) starting = false;
        throw err;
      }
      if (myGen !== gen) {
        stopTracks(stream);
        return { ok: false, reason: "aborted", stream: null, gen: myGen };
      }
      starting = false;
      return { ok: true, reason: null, stream, gen: myGen };
    },
  };
}

// ── 3. Snapshot-Safe Export & Download Utilities ────────────────────────────────────────────────

export function captureMelodyExportSnapshot(state) {
  const safeId =
    String(state.sourceId || "melody").replace(/[^a-z0-9_-]+/gi, "-").replace(/^-|-$/g, "") ||
    "melody";
  const rawProg =
    state.gmProgram === null || state.gmProgram === undefined || state.gmProgram === ""
      ? NaN
      : Number(state.gmProgram);
  const gmProgram = Number.isFinite(rawProg) ? clampNumber(Math.round(rawProg), 0, 127, 4) : 4;
  return Object.freeze({
    exportedAt: state.exportedAt || new Date().toISOString(),
    sourceId: safeId,
    sourceLabel: String(state.sourceLabel || safeId),
    sourceKind: String(state.sourceKind || "synth"),
    durationSec: Number(state.durationSec) || 0,
    bpm: Number(state.bpm) || 112,
    estimatedBpm: state.estimatedBpm ?? null,
    playbackRate: Number(state.playbackRate) || 1.0,
    quantizeGrid: String(state.quantizeGrid || "off"),
    scaleId: String(state.scaleId || "chromatic"),
    keyRootPc: state.keyRootPc ?? 0,
    loopEnabled: Boolean(state.loopEnabled),
    loopStartSec: Number(state.loopStartSec) || 0,
    loopEndSec: Number(state.loopEndSec) || 0,
    voiceId: String(state.voiceId || "rhodes"),
    voiceLabel: String(state.voiceLabel || "Warm Rhodes"),
    gmProgram,
    stagesAvailable: Object.freeze({
      basicPitch: Boolean(state.stagesAvailable?.basicPitch),
      crepe: Boolean(state.stagesAvailable?.crepe),
      genre: Boolean(state.stagesAvailable?.genre),
    }),
    timingsMs: Object.freeze({
      basicPitch: state.timingsMs?.basicPitch ?? null,
      crepe: state.timingsMs?.crepe ?? null,
      genre: state.timingsMs?.genre ?? null,
    }),
    key: state.key ? { ...state.key, scaleSet: undefined } : null,
    crepeSummary: state.crepeSummary ? { ...state.crepeSummary } : null,
    genreMatch: state.genreMatch ? { ...state.genreMatch } : null,
    genres: Array.isArray(state.genres) ? state.genres.map((g) => ({ ...g })) : [],
    chords: Array.isArray(state.chords) ? state.chords.map((c) => ({ ...c })) : [],
    notes: Array.isArray(state.notes)
      ? state.notes.map((n) => ({
        ...n,
        pitchBendPoints: Array.isArray(n.pitchBendPoints)
          ? n.pitchBendPoints.map((pt) => ({ ...pt }))
          : [],
      }))
      : [],
    tabNotes: Array.isArray(state.tabNotes) ? state.tabNotes.map((t) => ({ ...t })) : [],
  });
}

const activeDownloadUrls = new Map();

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 4000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard API unavailable");
}

// ── 4. Web Audio Polyphonic Synth + A-B Practice Loop Transport ─────────────────────────────────

class MelodyTransport {
  constructor(midiBridge) {
    this.midiBridge = midiBridge;
    this.ctx = null;
    this.playing = false;
    this.nodes = [];
    this.timers = [];
    this.rafId = null;
    this.loopTimer = null;
  }

  _ensureCtx() {
    if (!this.ctx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) throw new Error("Web Audio API is unavailable in this browser.");
      this.ctx = new AC();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  stop() {
    this.playing = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    clearTimeout(this.loopTimer);
    this.loopTimer = null;
    for (const id of this.timers) clearTimeout(id);
    this.timers = [];
    for (const n of this.nodes) {
      try {
        n.stop?.();
      } catch { /* already stopped */ }
      try {
        n.disconnect?.();
      } catch { /* ignore */ }
    }
    this.nodes = [];
    this.midiBridge?.allNotesOff();
  }

  _scheduleVoice(
    ctx,
    master,
    { midi, startAt, durSec, velocity, voice, pitchBendPoints, usePitchBend },
  ) {
    const freq = midiToFreq(midi);
    const vel = clampNumber(velocity / 127, 0.2, 1, 0.78);
    const env = ctx.createGain();
    env.connect(master);
    this.nodes.push(env);

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(Math.min(6000, Math.max(900, voice.filterHz)), startAt);
    filt.connect(env);

    const endAt = startAt + Math.max(0.06, durSec);
    if (voice.id === "saw-synth") {
      osc1.type = "sawtooth";
      osc2.type = "sawtooth";
      osc1.frequency.setValueAtTime(freq, startAt);
      osc2.frequency.setValueAtTime(freq, startAt);
      osc2.detune.setValueAtTime(voice.detuneCents || 7, startAt);
      filt.Q.value = 2.4;
      filt.frequency.exponentialRampToValueAtTime(Math.max(500, voice.filterHz * 0.45), endAt);
    } else if (voice.id === "nylon-guitar") {
      osc1.type = "triangle";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(freq, startAt);
      osc2.frequency.setValueAtTime(freq * 2, startAt);
      const g2 = ctx.createGain();
      g2.gain.setValueAtTime(0.35, startAt);
      g2.gain.exponentialRampToValueAtTime(0.02, startAt + Math.min(0.22, durSec));
      osc2.connect(g2);
      g2.connect(filt);
      osc1.connect(filt);
      this.nodes.push(g2);
    } else if (voice.id === "rhodes") {
      osc1.type = "sine";
      osc2.type = "triangle";
      osc1.frequency.setValueAtTime(freq, startAt);
      osc2.frequency.setValueAtTime(freq * 2, startAt);
      osc2.detune.setValueAtTime(voice.detuneCents || 3, startAt);
      const tine = ctx.createGain();
      tine.gain.setValueAtTime(0.28, startAt);
      tine.gain.exponentialRampToValueAtTime(0.04, startAt + Math.min(0.26, durSec));
      osc2.connect(tine);
      tine.connect(filt);
      osc1.connect(filt);
      this.nodes.push(tine);
    } else {
      // Electric piano
      osc1.type = "triangle";
      osc2.type = "sine";
      osc1.frequency.setValueAtTime(freq, startAt);
      osc2.frequency.setValueAtTime(freq * 2, startAt);
      const g2 = ctx.createGain();
      g2.gain.value = 0.24;
      osc2.connect(g2);
      g2.connect(filt);
      osc1.connect(filt);
      this.nodes.push(g2);
    }

    if (voice.id === "saw-synth") {
      osc1.connect(filt);
      osc2.connect(filt);
    }

    if (usePitchBend && Array.isArray(pitchBendPoints) && pitchBendPoints.length > 0) {
      osc1.detune.setValueAtTime(0, startAt);
      osc2.detune.setValueAtTime(voice.detuneCents || 0, startAt);
      for (const pt of pitchBendPoints) {
        const ptTime = startAt + clampNumber(pt.tNorm, 0, 1, 0) * Math.max(0.05, durSec);
        const cents = clampNumber(pt.cents, -200, 200, 0);
        osc1.detune.linearRampToValueAtTime(cents, ptTime);
        osc2.detune.linearRampToValueAtTime(cents + (voice.detuneCents || 0), ptTime);
      }
    }

    const atk = Math.max(0.004, voice.attackSec || 0.008);
    const peakGain = (voice.id === "saw-synth" ? 0.34 : 0.56) * vel;
    env.gain.setValueAtTime(0.0001, startAt);
    env.gain.linearRampToValueAtTime(peakGain, startAt + atk);
    env.gain.exponentialRampToValueAtTime(
      Math.max(0.0002, peakGain * 0.32),
      startAt + Math.min(voice.decaySec || 0.9, durSec),
    );
    env.gain.exponentialRampToValueAtTime(0.0001, endAt + 0.14);

    osc1.start(startAt);
    osc2.start(startAt);
    osc1.stop(endAt + 0.16);
    osc2.stop(endAt + 0.16);
    this.nodes.push(osc1, osc2, filt);
  }

  _scheduleMetronome(ctx, master, startWall, spanSec, bpm, rate) {
    const beatSec = (60 / clampNumber(bpm, 40, 240, 112)) / rate;
    if (beatSec <= 0.05) return;
    let beatIdx = 0;
    for (let t = 0; t < spanSec - 0.02; t += beatSec) {
      const clickAt = startWall + t;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(beatIdx % 4 === 0 ? 1320 : 880, clickAt);
      gain.gain.setValueAtTime(0.0001, clickAt);
      gain.gain.linearRampToValueAtTime(beatIdx % 4 === 0 ? 0.24 : 0.14, clickAt + 0.003);
      gain.gain.exponentialRampToValueAtTime(0.0001, clickAt + 0.045);
      osc.connect(gain);
      gain.connect(master);
      osc.start(clickAt);
      osc.stop(clickAt + 0.05);
      this.nodes.push(osc, gain);
      beatIdx++;
    }
  }

  auditionNote(midi, { voiceId = "rhodes", cents = 0, durationSec = 0.38 } = {}) {
    try {
      const ctx = this._ensureCtx();
      const master = ctx.createGain();
      master.gain.value = 0.26;
      master.connect(ctx.destination);
      const voice = getSynthVoiceById(voiceId);
      const now = ctx.currentTime + 0.01;
      const pts = Math.abs(cents) >= 5 ? [{ tNorm: 0, cents }, { tNorm: 1, cents }] : [];
      this._scheduleVoice(ctx, master, {
        midi,
        startAt: now,
        durSec: durationSec,
        velocity: 100,
        voice,
        pitchBendPoints: pts,
        usePitchBend: pts.length > 0,
      });
      this.midiBridge?.sendNoteOn(midi, 100);
      const offId = setTimeout(
        () => this.midiBridge?.sendNoteOff(midi),
        Math.round(durationSec * 1000),
      );
      this.timers.push(offId);
    } catch { /* ignore headless audio restrictions */ }
  }

  play({
    notes,
    totalSec,
    voiceId = "rhodes",
    rate = 1.0,
    bpm = 112,
    loopEnabled = false,
    loopStartSec = 0,
    loopEndSec = totalSec,
    metronome = false,
    usePitchBend = true,
    onTime,
    onEnd,
  }) {
    this.stop();
    const list = Array.isArray(notes) ? notes : [];
    if (list.length === 0) {
      onEnd?.();
      return;
    }
    const ctx = this._ensureCtx();
    const voice = getSynthVoiceById(voiceId);
    const safeRate = clampNumber(rate, 0.5, 1.5, 1.0);
    const winStart = loopEnabled ? clampNumber(loopStartSec, 0, totalSec, 0) : 0;
    const winEnd = loopEnabled && loopEndSec > winStart + 0.15
      ? clampNumber(loopEndSec, winStart + 0.15, totalSec, totalSec)
      : totalSec;
    const winSpanRaw = Math.max(0.25, winEnd - winStart);
    const winSpanScaled = winSpanRaw / safeRate;

    const activeNotes = list.filter((n) => n.startSec < winEnd && n.endSec > winStart);
    this.playing = true;

    const schedulePass = () => {
      if (!this.playing) return;
      for (const id of this.timers) clearTimeout(id);
      this.timers = [];
      for (const n of this.nodes) {
        try {
          n.stop?.();
        } catch { /* ignore */ }
        try {
          n.disconnect?.();
        } catch { /* ignore */ }
      }
      this.nodes = [];

      const now = ctx.currentTime + 0.04;
      const master = ctx.createGain();
      master.gain.value = 0.25;
      master.connect(ctx.destination);
      this.nodes.push(master);

      if (metronome) {
        this._scheduleMetronome(ctx, master, now, winSpanScaled, bpm, safeRate);
      }

      for (const n of activeNotes) {
        const relStart = Math.max(0, n.startSec - winStart) / safeRate;
        const relEnd = Math.min(winSpanRaw, n.endSec - winStart) / safeRate;
        const dur = Math.max(0.06, relEnd - relStart);
        this._scheduleVoice(ctx, master, {
          midi: n.midi,
          startAt: now + relStart,
          durSec: dur,
          velocity: n.velocity ?? 96,
          voice,
          pitchBendPoints: n.pitchBendPoints,
          usePitchBend,
        });

        if (this.midiBridge) {
          const onMs = Math.max(0, Math.round((relStart + 0.04) * 1000));
          const offMs = Math.max(onMs + 40, Math.round((relStart + dur + 0.04) * 1000));
          this.timers.push(setTimeout(() => {
            if (!this.playing) return;
            if (usePitchBend && Number.isFinite(n.meanCents)) {
              this.midiBridge.sendPitchBend(n.meanCents);
            }
            this.midiBridge.sendNoteOn(n.midi, n.velocity ?? 96);
          }, onMs));
          this.timers.push(setTimeout(() => {
            this.midiBridge.sendNoteOff(n.midi);
          }, offMs));
        }
      }

      const tick = () => {
        if (!this.playing) return;
        const elapsedRaw = (ctx.currentTime - now) * safeRate;
        const songSec = clampNumber(winStart + elapsedRaw, winStart, winEnd, winStart);
        onTime?.(songSec);
        if (ctx.currentTime < now + winSpanScaled + 0.05) {
          this.rafId = requestAnimationFrame(tick);
        }
      };
      if (this.rafId !== null) cancelAnimationFrame(this.rafId);
      this.rafId = requestAnimationFrame(tick);

      this.loopTimer = setTimeout(() => {
        if (!this.playing) return;
        if (loopEnabled) {
          this.midiBridge?.allNotesOff();
          schedulePass();
        } else {
          this.stop();
          onTime?.(-1);
          onEnd?.();
        }
      }, Math.ceil((winSpanScaled + 0.12) * 1000));
    };

    schedulePass();
  }
}

// ── 5. Audio Decoding & Design Token Helpers ────────────────────────────────────────────────────

async function decodeAudioBufferToDualRates(arrayBuffer) {
  const AC = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (!AC) throw new Error("OfflineAudioContext is unavailable in this browser.");
  const probeCtx = new AC(1, 1, BASIC_PITCH_SR);
  const decoded = await probeCtx.decodeAudioData(arrayBuffer.slice(0));
  const channels = decoded.numberOfChannels || 1;
  const maxSamples22k = Math.round(MAX_CLIP_SECONDS * BASIC_PITCH_SR);
  const trimmed = decoded.length > maxSamples22k;
  const len22k = Math.min(decoded.length, maxSamples22k);
  const pcm22k = new Float32Array(len22k);

  for (let c = 0; c < channels; c++) {
    const ch = decoded.getChannelData(c);
    for (let i = 0; i < len22k; i++) pcm22k[i] += ch[i] / channels;
  }

  let pcm16k;
  const len16k = Math.max(1, Math.round((len22k / BASIC_PITCH_SR) * CREPE_SR));
  try {
    const off16 = new AC(1, len16k, CREPE_SR);
    const srcBuf = off16.createBuffer(1, len22k, BASIC_PITCH_SR);
    srcBuf.copyToChannel(pcm22k, 0);
    const src = off16.createBufferSource();
    src.buffer = srcBuf;
    src.connect(off16.destination);
    src.start(0);
    const rendered = await off16.startRendering();
    pcm16k = rendered.getChannelData(0).slice();
  } catch {
    pcm16k = resampleLinear(pcm22k, BASIC_PITCH_SR, CREPE_SR);
  }

  return {
    pcm22k,
    pcm16k,
    durationSec: len22k / BASIC_PITCH_SR,
    trimmed,
  };
}

function resolveDesignTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: get("--color", "rgb(25 24 22)"),
    background: get("--background", "rgb(249 248 244)"),
    bgSecondary: get("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: get("--bg-raised", "rgb(255 255 255)"),
    border: get("--border", "rgb(226 221 211)"),
    borderStrong: get("--border-strong", "rgb(133 126 116)"),
    muted: get("--muted", "rgb(87 83 78)"),
    accent: get("--accent", "rgb(63 53 232)"),
    accentHover: get("--accent-hover", "rgb(49 40 204)"),
    accentInk: get("--accent-ink", "rgb(255 255 255)"),
    good: get("--good", "rgb(21 108 50)"),
    warn: get("--warn", "rgb(138 90 0)"),
    bad: get("--bad", "rgb(180 35 24)"),
    fontDisplay: get("--font-display", "Georgia, serif"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

function colorWithAlpha(cssColor, alpha) {
  const a = clampNumber(alpha, 0, 1, 1);
  const s = String(cssColor || "").trim();
  const hex6 = s.match(/^#([0-9a-f]{6})$/i);
  if (hex6) {
    const h = hex6[1];
    return `rgba(${parseInt(h.slice(0, 2), 16)}, ${parseInt(h.slice(2, 4), 16)}, ${
      parseInt(h.slice(4, 6), 16)
    }, ${a.toFixed(3)})`;
  }
  const hex3 = s.match(/^#([0-9a-f]{3})$/i);
  if (hex3) {
    const h = hex3[1];
    return `rgba(${parseInt(h[0] + h[0], 16)}, ${parseInt(h[1] + h[1], 16)}, ${
      parseInt(h[2] + h[2], 16)
    }, ${a.toFixed(3)})`;
  }
  const rgb = s.match(/^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i);
  if (rgb) {
    return `rgba(${rgb[1]}, ${rgb[2]}, ${rgb[3]}, ${a.toFixed(3)})`;
  }
  return s;
}

function sizeCanvasHiDpi(canvas, cssWidth, cssHeight) {
  const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const w = Math.max(200, Math.round(cssWidth));
  const h = Math.max(110, Math.round(cssHeight));
  const pxW = Math.round(w * dpr);
  const pxH = Math.round(h * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, dpr };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

// ── 6. Main Interactive Melody Studio Controller ────────────────────────────────────────────────

export async function initMelodyStudio({ createModelLoader, createModelPack }) {
  const $ = (id) => document.getElementById(id);

  const presetStrip = $("presetStrip");
  const runAllBtn = $("runAllBtn");
  const runBpBtn = $("runBpBtn");
  const runCrepeBtn = $("runCrepeBtn");
  const runGenreBtn = $("runGenreBtn");
  const uploadBtn = $("uploadBtn");
  const fileInput = $("fileInput");
  const micBtn = $("micBtn");
  const sourcePlayer = $("sourcePlayer");
  const stageStatus = $("stageStatus");
  const pipelineProgress = $("pipelineProgress");
  const composerBeacon = $("composerBeacon");
  const composerBeaconText = $("composerBeaconText");
  const clipCaption = $("clipCaption");

  // Tuner + Pitch Ribbon
  const tunerNote = $("tunerNote");
  const tunerHz = $("tunerHz");
  const tunerCents = $("tunerCents");
  const tunerBadge = $("tunerBadge");
  const tunerNeedle = $("tunerNeedle");
  const tunerConf = $("tunerConf");
  const pitchCanvas = $("pitchCanvas");
  const pitchRibbonNote = $("pitchRibbonNote");

  // Piano Roll & Guitar TAB
  const rollCanvas = $("rollCanvas");
  const tabCanvas = $("tabCanvas");
  const chordStrip = $("chordStrip");
  const asciiTabPre = $("asciiTabPre");
  const copyTabBtn = $("copyTabBtn");

  // Edit & Practice Controls
  const toolSelectBtn = $("toolSelectBtn");
  const toolDrawBtn = $("toolDrawBtn");
  const deleteNoteBtn = $("deleteNoteBtn");
  const transposeUpBtn = $("transposeUpBtn");
  const transposeDownBtn = $("transposeDownBtn");
  const resetEditsBtn = $("resetEditsBtn");
  const noteInspectorText = $("noteInspectorText");
  const noteRail = $("noteRail");

  const playBtn = $("playBtn");
  const loopToggleBtn = $("loopToggleBtn");
  const metroToggleBtn = $("metroToggleBtn");
  const pitchBendToggle = $("pitchBendToggle");
  const speedInput = $("speedInput");
  const speedOut = $("speedOut");
  const bpmInput = $("bpmInput");
  const bpmOut = $("bpmOut");
  const snapEstBpmBtn = $("snapEstBpmBtn");
  const loopStartInput = $("loopStartInput");
  const loopStartOut = $("loopStartOut");
  const loopEndInput = $("loopEndInput");
  const loopEndOut = $("loopEndOut");
  const resetLoopBtn = $("resetLoopBtn");

  const profileSelect = $("profileSelect");
  const gridSelect = $("gridSelect");
  const scaleSelect = $("scaleSelect");
  const rootSelect = $("rootSelect");
  const voiceSelect = $("voiceSelect");
  const voiceAutoNote = $("voiceAutoNote");

  // Web MIDI + Exports + Genre + Metrics
  const connectMidiBtn = $("connectMidiBtn");
  const midiPortSelect = $("midiPortSelect");
  const midiStatus = $("midiStatus");

  const dlMidBtn = $("dlMidBtn");
  const dlWavBtn = $("dlWavBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const dlJsonBtn = $("dlJsonBtn");
  const midiMeta = $("midiMeta");
  const midiHex = $("midiHex");

  const genreBarsHost = $("genreBarsHost");
  const genreHeadline = $("genreHeadline");

  const mStages = $("mStages");
  const mKey = $("mKey");
  const mBpm = $("mBpm");
  const mNotes = $("mNotes");
  const mTuning = $("mTuning");
  const mGenre = $("mGenre");
  const mLatency = $("mLatency");

  const bpClient = new BasicPitchStageClient();
  const crepeClient = new CrepeStageClient();
  const genreClient = new GenreStageClient();
  const midiBridge = new WebMidiBridge();
  const transport = new MelodyTransport(midiBridge);
  const micGuard = createMicSessionGuard();

  let bpReady = false;
  let crepeReady = false;
  let genreReady = false;
  let bpActiveRunId = 0;
  let crepeActiveRunId = 0;
  let genreActiveRunId = 0;
  let runSeq = 0;
  let sampleSeq = 0;
  let pendingReadyRerun = false;

  // Source audio state
  let currentSource = null; // { id, label, kind, pcm22k, pcm16k, durationSec, defaultBpm, defaultVoice }
  let sourceAudioUrl = null;

  // Stage inference results
  let bpResult = null; // { note, onset, frames, keys, midiLow, frameSec, ms, device }
  let crepeResult = null; // { f0, conf, times, activations, nFrames, nBins, frameSec, durationS, ms, device }
  let genreResult = null; // { labels, ms, device, durationS }

  // Editable note state
  let manualAddedNotes = [];
  let deletedNoteIds = new Set();
  let pitchOverrides = new Map(); // id -> midi delta
  let rawBaseNotes = [];
  let activeNotes = [];
  let activeTabNotes = [];
  let activeChords = [];
  let detectedKey = estimateKey([]);
  let estimatedTempo = { bpm: 108, confidence: "low" };
  let crepeSummary = summarizeCrepeContour(null);
  let genreMatch = matchSynthVoiceForGenre([]);
  let lastMidiPkg = null;

  // Interactive UI controls
  let editTool = "select"; // "select" | "draw"
  let selectedNoteId = null;
  let hoverPlayheadSec = -1;
  let playheadSec = -1;
  let bpm = 108;
  let playbackRate = 1.0;
  let quantizeGrid = "off";
  let scaleId = "chromatic";
  let keyRootMode = "auto"; // "auto" | "0".."11"
  let profileId = "balanced";
  let voiceId = "rhodes";
  let manualVoiceOverride = false;
  let loopEnabled = true;
  let loopStartSec = 0;
  let loopEndSec = 3.4;
  let metronomeEnabled = false;
  let usePitchBend = true;
  let draggingHandle = null; // "a" | "b" | null
  let rollLayout = null;
  let tabHitBoxes = [];

  // Live microphone state
  let micActive = false;
  let micStream = null;
  let micCtx = null;
  let micNode = null;
  let micChunks = [];
  let micRing = new Float32Array(2048);
  let micRingFilled = 0;
  let micStreamTimer = null;
  let micStopTimer = null;
  let liveTunerTrail = [];

  const isBpBusy = () => bpActiveRunId !== 0;
  const isCrepeBusy = () => crepeActiveRunId !== 0;
  const isGenreBusy = () => genreActiveRunId !== 0;
  const anyBusy = () => isBpBusy() || isCrepeBusy() || isGenreBusy();
  const micLocked = () => micActive || micGuard.starting;

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  function updateTunerDisplay(
    pitchInfo,
    conf = 0,
    badgeLabel = "CREPE",
    { detailText = null } = {},
  ) {
    if (!pitchInfo || pitchInfo.midi == null || conf < 0.35) {
      tunerNote.textContent = "—";
      tunerHz.textContent = "— Hz";
      tunerCents.textContent = "0¢";
      tunerCents.dataset.zone = "idle";
      tunerConf.textContent = detailText ??
        (conf > 0 ? `${Math.round(conf * 100)}% confidence` : "unvoiced");
      tunerBadge.textContent = badgeLabel;
      tunerNeedle.style.setProperty("--needle-deg", "0deg");
      return;
    }
    const cents = clampNumber(pitchInfo.cents, -50, 50, 0);
    const absC = Math.abs(cents);
    const zone = absC <= 12 ? "good" : absC <= 26 ? "warn" : "bad";
    const deg = (cents / 50) * 44;
    tunerNote.textContent = pitchInfo.noteName;
    tunerHz.textContent = `${pitchInfo.hz.toFixed(1)} Hz`;
    tunerCents.textContent = formatCents(cents);
    tunerCents.dataset.zone = zone;
    tunerConf.textContent = detailText ?? `${Math.round(conf * 100)}% confidence`;
    tunerBadge.textContent = badgeLabel;
    tunerNeedle.style.setProperty("--needle-deg", `${deg.toFixed(1)}deg`);
  }

  function sampleCrepeAtTime(sec) {
    if (!crepeResult || !crepeResult.times || crepeResult.times.length === 0) return null;
    const { times, f0, conf } = crepeResult;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < times.length; i++) {
      const d = Math.abs(times[i] - sec);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestDist > 0.12) return null;
    return {
      hz: f0[bestIdx],
      conf: conf[bestIdx],
      info: freqToPitchInfo(f0[bestIdx]),
    };
  }

  function getActiveRootPc() {
    if (keyRootMode === "auto") return detectedKey?.rootPc ?? 0;
    return clampNumber(Number(keyRootMode), 0, 11, 0);
  }

  function getCurrentDurationSec() {
    if (currentSource?.durationSec > 0) {
      return Math.max(0.8, Math.min(MAX_CLIP_SECONDS, currentSource.durationSec));
    }
    const crepeDur = crepeResult?.durationS || 0;
    const bpDur = bpResult ? bpResult.frames * bpResult.frameSec : 0;
    return Math.max(0.8, Math.min(MAX_CLIP_SECONDS, Math.max(3.4, crepeDur, bpDur)));
  }

  function resetManualEdits() {
    manualAddedNotes = [];
    deletedNoteIds.clear();
    pitchOverrides.clear();
    selectedNoteId = null;
  }

  function rebuildMusicalState({ preserveLoop = true } = {}) {
    const totalSec = getCurrentDurationSec();
    const prof = EXTRACTION_PROFILES[profileId] || EXTRACTION_PROFILES.balanced;

    const extracted = bpResult
      ? extractPolyphonicNotes(bpResult, { ...prof, maxDurationSec: totalSec })
      : [];
    const combined = [
      ...extracted.filter((n) => !deletedNoteIds.has(n.id)),
      ...manualAddedNotes.filter((n) => !deletedNoteIds.has(n.id)),
    ].map((n) => {
      const delta = pitchOverrides.get(n.id) || 0;
      const adjustedMidi = Math.max(21, Math.min(108, n.midi + delta));
      return {
        ...n,
        midi: adjustedMidi,
        rawMidi: adjustedMidi,
        name: midiToName(adjustedMidi),
      };
    });

    rawBaseNotes = attachCrepePitchBends(combined, crepeResult, { confThreshold: 0.42 });
    detectedKey = estimateKey(rawBaseNotes);
    estimatedTempo = estimateTempo(rawBaseNotes, currentSource?.defaultBpm || 112);

    const rootPc = getActiveRootPc();
    activeNotes = transformNotes(rawBaseNotes, {
      bpm,
      grid: quantizeGrid,
      rootPc,
      scaleId,
    });
    activeNotes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);

    activeChords = detectChordProgression(activeNotes, {
      windowSec: Math.max(0.55, (60 / bpm) * 2),
    });
    const tabRes = notesToGuitarTab(activeNotes);
    activeTabNotes = tabRes.tabNotes;
    crepeSummary = summarizeCrepeContour(crepeResult, { confThreshold: 0.45 });
    genreMatch = matchSynthVoiceForGenre(genreResult?.labels || []);

    if (genreResult?.labels?.length && !manualVoiceOverride && genreMatch.voice) {
      voiceId = genreMatch.voice.id;
      voiceSelect.value = voiceId;
    }

    if (!preserveLoop || loopEndSec > totalSec || loopEndSec <= loopStartSec + 0.15) {
      loopStartSec = 0;
      loopEndSec = +totalSec.toFixed(2);
    }

    loopStartInput.max = totalSec.toFixed(2);
    loopEndInput.max = totalSec.toFixed(2);
    loopStartInput.value = loopStartSec.toFixed(2);
    loopEndInput.value = loopEndSec.toFixed(2);
    loopStartOut.textContent = `${loopStartSec.toFixed(2)}s`;
    loopEndOut.textContent = `${loopEndSec.toFixed(2)}s`;

    if (selectedNoteId && !activeNotes.some((n) => n.id === selectedNoteId)) {
      selectedNoteId = null;
    }

    const activeVoice = getSynthVoiceById(voiceId);
    lastMidiPkg = encodeStandardMidiFile(activeNotes, {
      bpm,
      trackName: `WebAI Melody - ${currentSource?.label || "Clip"}`,
      gmProgram: activeVoice.gmProgram,
      includePitchBends: usePitchBend,
    });

    renderAllPanels();
    syncControls();
    drawAllCanvases();
  }

  function renderChordStrip() {
    chordStrip.replaceChildren();
    if (activeChords.length === 0) {
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = bpResult
        ? "No multi-note harmonic slices detected (try Sensitive Hum profile)."
        : "Load the music models below to detect chords & MIDI notes.";
      chordStrip.append(span);
      return;
    }
    const t = playheadSec >= 0 ? playheadSec : hoverPlayheadSec;
    for (const ch of activeChords) {
      const card = document.createElement("div");
      card.className = "chord-chip";
      if (t >= ch.startSec && t <= ch.endSec) card.classList.add("active");
      const name = document.createElement("strong");
      name.textContent = ch.chord;
      const meta = document.createElement("span");
      meta.textContent = `${ch.startSec.toFixed(1)}–${ch.endSec.toFixed(1)}s · ${ch.quality}`;
      card.append(name, meta);
      chordStrip.append(card);
    }
  }

  function renderGenreBars() {
    genreBarsHost.replaceChildren();
    const labels = genreResult?.labels || [];
    if (labels.length === 0) {
      genreHeadline.textContent = genreReady
        ? "Click Genre to classify musical feel & auto-match the synth patch."
        : "Load the Genre model below to auto-match the synth patch.";
      const p = document.createElement("p");
      p.className = "muted";
      p.style.margin = "0.25rem 0 0";
      p.textContent =
        "10 GTZAN genres (blues, classical, country, disco, hip-hop, jazz, metal, pop, reggae, rock).";
      genreBarsHost.append(p);
      return;
    }

    const sorted = [...labels].sort((a, b) => (b.score || 0) - (a.score || 0));
    const top = sorted[0];
    const topPct = Math.round(clampNumber(top.score, 0, 1, 0) * 100);
    genreHeadline.textContent =
      `${genreMatch.genreLabel} (${topPct}%) · Suggested patch: ${genreMatch.voice.label}`;

    for (let i = 0; i < Math.min(6, sorted.length); i++) {
      const item = sorted[i];
      const pct = Math.round(clampNumber(item.score, 0, 1, 0) * 100);
      const row = document.createElement("div");
      row.className = i === 0 ? "genre-row top" : "genre-row";

      const lbl = document.createElement("span");
      lbl.className = "genre-label";
      lbl.textContent = GTZAN_GENRE_LABELS[String(item.label).toLowerCase()] || item.label;

      const track = document.createElement("span");
      track.className = "genre-track";
      const fill = document.createElement("span");
      fill.className = "genre-fill";
      fill.style.width = `${Math.max(2, pct)}%`;
      track.append(fill);

      const val = document.createElement("span");
      val.className = "genre-val";
      val.textContent = `${pct}%`;

      row.append(lbl, track, val);
      genreBarsHost.append(row);
    }
  }

  function renderNoteInspectorAndRail() {
    const sel = activeNotes.find((n) => n.id === selectedNoteId) || null;
    if (!sel) {
      noteInspectorText.textContent = activeNotes.length
        ? `${activeNotes.length} notes ready — click any Piano Roll bar or TAB fret to inspect, transpose, or delete; switch to Draw mode to add notes.`
        : "Load Basic Pitch below or switch to Draw Note to sketch notes directly on the Piano Roll.";
    } else {
      const tab = activeTabNotes.find((t) => t.id === sel.id);
      const bendStr = sel.meanCents != null ? ` · CREPE ${formatCents(sel.meanCents)}` : "";
      const snapStr = sel.snappedFromMidi != null
        ? ` (snapped from ${midiToName(sel.snappedFromMidi)})`
        : "";
      const tabStr = tab ? ` · Guitar ${tab.stringName}-str fret ${tab.fret}` : "";
      noteInspectorText.textContent =
        `Selected ${sel.name}${snapStr} · MIDI ${sel.midi} (${
          midiToFreq(sel.midi).toFixed(1)
        } Hz) · ` +
        `${sel.startSec.toFixed(2)}s (${Math.round(sel.durSec * 1000)} ms)${bendStr}${tabStr}`;
      if (sel.meanCents != null) {
        updateTunerDisplay(
          {
            hz: +(midiToFreq(sel.midi) * Math.pow(2, sel.meanCents / 1200)).toFixed(1),
            midi: sel.midi,
            noteName: sel.name,
            cents: sel.meanCents,
          },
          sel.conf || 0.85,
          "Selected Note",
        );
      }
    }

    // Accessible keyboard note-chip rail (first 16 notes for rapid roving selection without DOM bloat)
    noteRail.replaceChildren();
    const visible = activeNotes.slice(0, 16);
    for (const n of visible) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = n.id === selectedNoteId
        ? "secondary note-pill active"
        : "secondary note-pill";
      btn.setAttribute("aria-pressed", String(n.id === selectedNoteId));
      const bendTag = n.meanCents != null && Math.abs(n.meanCents) >= 8
        ? ` ${formatCents(n.meanCents)}`
        : "";
      btn.textContent = `${n.name}${bendTag}`;
      btn.title = `${n.name} at ${n.startSec.toFixed(2)}s (${Math.round(n.durSec * 1000)} ms)`;
      btn.addEventListener("click", () => {
        selectedNoteId = n.id;
        transport.auditionNote(n.midi, { voiceId, cents: n.meanCents || 0 });
        renderNoteInspectorAndRail();
        syncControls();
        drawAllCanvases();
      });
      noteRail.append(btn);
    }
    if (activeNotes.length > visible.length) {
      const more = document.createElement("span");
      more.className = "muted";
      more.style.fontFamily = "var(--font-mono)";
      more.style.fontSize = "0.75rem";
      more.textContent = `+${activeNotes.length - visible.length} more on roll`;
      noteRail.append(more);
    }
  }

  function renderAllPanels() {
    renderChordStrip();
    renderGenreBars();
    renderNoteInspectorAndRail();

    const totalSec = getCurrentDurationSec();
    asciiTabPre.textContent = formatAsciiTab(activeTabNotes, totalSec);

    // Metrics strip
    const stages = [
      bpResult ? "Basic Pitch" : null,
      crepeResult ? "CREPE" : null,
      genreResult ? "Genre" : null,
    ].filter(Boolean);
    mStages.textContent = stages.length ? `${stages.length}/3 (${stages.join(" · ")})` : "Waiting";
    mKey.textContent = detectedKey?.label || "—";
    mBpm.textContent = `${bpm} BPM` + (estimatedTempo?.bpm ? ` (est ${estimatedTempo.bpm})` : "");
    mNotes.textContent = activeNotes.length
      ? `${activeNotes.length} notes · ${activeChords.length} chords`
      : "—";
    mTuning.textContent = crepeSummary.voicedFrames > 0
      ? `${crepeSummary.medianNote} · ${crepeSummary.inTunePct}% in-tune (±${crepeSummary.meanAbsCents}¢)`
      : "—";
    mGenre.textContent = genreResult?.labels?.length
      ? `${genreMatch.genreLabel} (${Math.round(genreMatch.score * 100)}%)`
      : "—";

    const latParts = [];
    if (bpResult) latParts.push(`BP ${bpResult.ms}ms`);
    if (crepeResult) latParts.push(`CREPE ${crepeResult.ms}ms`);
    if (genreResult) latParts.push(`Genre ${genreResult.ms}ms`);
    mLatency.textContent = latParts.length ? latParts.join(" · ") : "—";

    voiceAutoNote.textContent = genreResult?.labels?.length
      ? manualVoiceOverride
        ? `Manual voice override (${
          getSynthVoiceById(voiceId).label
        }); DistilHuBERT suggested ${genreMatch.voice.label}.`
        : `Auto-matched from DistilHuBERT: ${genreMatch.reason}`
      : `Active synth patch: ${getSynthVoiceById(voiceId).label} (${
        getSynthVoiceById(voiceId).description
      }).`;

    // SMF Binary Header Inspection
    if (lastMidiPkg && activeNotes.length > 0) {
      const hdr = parseStandardMidiHeader(lastMidiPkg.bytes);
      midiMeta.textContent =
        `SMF Format ${hdr.format} · ${hdr.tracks} track · ${hdr.tpq} TPQ · ${lastMidiPkg.bpm} BPM · ` +
        `${lastMidiPkg.noteCount} notes · ${lastMidiPkg.pitchBendCount} CREPE pitch-bend events · ` +
        `${lastMidiPkg.bytes.length} bytes (valid ${hdr.headerTag}/${hdr.trackTag})`;
      midiHex.textContent = `Bytes [0..35]: ${lastMidiPkg.hexHeader}\n` +
        `Chunks: ${hdr.headerTag} (len=${hdr.headerLen}) · ${hdr.trackTag} (len=${hdr.trackLen}, exactMatch=${hdr.matchesSize})`;
    } else {
      midiMeta.textContent =
        "Run Basic Pitch or draw notes on the Piano Roll to generate binary SMF bytes.";
      midiHex.textContent = "4d 54 68 64 (MThd) header preview will appear once notes are present.";
    }

    // Seed Chromatic Tuner with CREPE median if idle & not actively hovered
    if (!micActive && playheadSec < 0 && hoverPlayheadSec < 0 && !selectedNoteId) {
      if (crepeSummary.medianHz) {
        const peakPct = Math.round((crepeSummary.peakConfidence || 0) * 100);
        updateTunerDisplay(
          freqToPitchInfo(crepeSummary.medianHz),
          crepeSummary.peakConfidence || 0.8,
          "CREPE Median",
          { detailText: `${crepeSummary.voicedPct}% voiced · peak ${peakPct}%` },
        );
      } else {
        updateTunerDisplay(null, 0, "CREPE");
      }
    }
  }

  let packBar = null;
  const stageLoaders = {};
  let packing = false;
  let packPercent = null;
  let pendingRunMode = null;

  function syncControls() {
    const busy = anyBusy();
    const micLock = micLocked();
    const hasSrc = Boolean(currentSource);
    const bpUp = bpReady && bpClient.ready;
    const crepeUp = crepeReady && crepeClient.ready;
    const genreUp = genreReady && genreClient.ready;
    const anyReady = bpUp || crepeUp || genreUp;
    const allReady = bpUp && crepeUp && genreUp;
    const readyCount = [bpUp, crepeUp, genreUp].filter(Boolean).length;

    // Never leave primary Composer CTAs dead on fresh visit: click triggers real download + auto-run.
    runAllBtn.disabled = busy || !hasSrc || micLock || packing;
    runBpBtn.disabled = busy || !hasSrc || micLock || packing;
    runCrepeBtn.disabled = busy || !hasSrc || micLock || packing;
    runGenreBtn.disabled = busy || !hasSrc || micLock || packing;

    if (packing) {
      runAllBtn.textContent = packPercent != null
        ? `Loading AI… (${packPercent}%)`
        : "Loading Music Models…";
    } else if (allReady) {
      runAllBtn.textContent = "Analyze Take";
    } else if (anyReady) {
      runAllBtn.textContent = `Run ${readyCount} Ready Model${readyCount === 1 ? "" : "s"}`;
    } else {
      runAllBtn.textContent = `Enable AI & Analyze (~${TOTAL_CORE_SIZE_MB} MB)`;
    }

    runBpBtn.textContent = bpUp ? "Notes" : `Notes (~${BASIC_PITCH_SIZE_MB} MB)`;
    runCrepeBtn.textContent = crepeUp ? "Pitch" : `Pitch (~${CREPE_SIZE_MB} MB)`;
    runGenreBtn.textContent = genreUp ? "Genre" : `Genre (~${GENRE_SIZE_MB} MB)`;

    if (composerBeacon && composerBeaconText) {
      if (micActive || micGuard.starting) {
        composerBeacon.dataset.state = "recording";
        composerBeaconText.textContent = "Live Mic Tuner";
      } else if (busy || packing) {
        composerBeacon.dataset.state = "busy";
        composerBeaconText.textContent = packing ? "Loading AI" : "Transcribing";
      } else if (anyReady) {
        composerBeacon.dataset.state = "ready";
        composerBeaconText.textContent = allReady ? "3/3 Ready" : `${readyCount}/3 Ready`;
      } else {
        composerBeacon.dataset.state = "idle";
        composerBeaconText.textContent = "Composer Ready";
      }
    }

    // Lock file upload, presets, and double-start mic while inference or mic capture/start is active
    fileInput.disabled = busy || micLock;
    uploadBtn.disabled = busy || micLock;
    micBtn.disabled = busy || micGuard.starting;
    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      btn.disabled = busy || micLock;
    }

    const hasNotes = activeNotes.length > 0;
    const hasSel = Boolean(selectedNoteId && activeNotes.some((n) => n.id === selectedNoteId));
    playBtn.disabled = !hasNotes;
    playBtn.textContent = transport.playing ? "Stop Synth / MIDI" : "Play Practice Loop";
    deleteNoteBtn.disabled = !hasSel;
    transposeUpBtn.disabled = !hasSel;
    transposeDownBtn.disabled = !hasSel;
    resetEditsBtn.disabled = manualAddedNotes.length === 0 && deletedNoteIds.size === 0 &&
      pitchOverrides.size === 0;
    snapEstBpmBtn.disabled = !hasNotes;
    copyTabBtn.disabled = activeTabNotes.length === 0;

    dlMidBtn.disabled = !hasNotes;
    dlWavBtn.disabled = !hasNotes;
    dlCsvBtn.disabled = !hasNotes;
    dlJsonBtn.disabled = !hasSrc || (!bpResult && !crepeResult && !genreResult && !hasNotes);

    toolSelectBtn.classList.toggle("active", editTool === "select");
    toolSelectBtn.setAttribute("aria-pressed", String(editTool === "select"));
    toolDrawBtn.classList.toggle("active", editTool === "draw");
    toolDrawBtn.setAttribute("aria-pressed", String(editTool === "draw"));

    loopToggleBtn.classList.toggle("active", loopEnabled);
    loopToggleBtn.setAttribute("aria-checked", String(loopEnabled));
    loopToggleBtn.textContent = loopEnabled ? "A-B Loop: ON" : "A-B Loop: OFF";

    metroToggleBtn.classList.toggle("active", metronomeEnabled);
    metroToggleBtn.setAttribute("aria-checked", String(metronomeEnabled));
    metroToggleBtn.textContent = metronomeEnabled ? "Metronome: ON" : "Metronome: OFF";

    pitchBendToggle.classList.toggle("active", usePitchBend);
    pitchBendToggle.setAttribute("aria-checked", String(usePitchBend));

    speedOut.textContent = `${playbackRate.toFixed(2)}×`;
    bpmOut.textContent = `${bpm} BPM`;
    loopStartOut.textContent = `${loopStartSec.toFixed(2)}s`;
    loopEndOut.textContent = `${loopEndSec.toFixed(2)}s`;
  }

  // ── 7. HiDPI Reactive Canvas Suite (CREPE Pitch Ribbon, Piano Roll, Guitar TAB) ───────────────

  function drawPitchRibbonCanvas() {
    const rect = pitchCanvas.getBoundingClientRect();
    const cssW = rect.width || 640;
    const compact = cssW < 460;
    const cssH = compact ? 118 : 126;
    const { ctx, w, h } = sizeCanvasHiDpi(pitchCanvas, cssW, cssH);
    const tokens = resolveDesignTokens();

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, w, h);

    const padL = compact ? 36 : 46;
    const padR = compact ? 18 : 16;
    const padT = 14;
    const padB = 22;
    const plotW = Math.max(80, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);
    const totalSec = getCurrentDurationSec();

    const bounds = computePianoRollBounds(activeNotes, crepeResult, { confThreshold: 0.42 });
    const minMidi = bounds.minMidi;
    const maxMidi = bounds.maxMidi;
    const spanMidi = Math.max(12, maxMidi - minMidi);

    const yForMidi = (m) => padT + (1 - (m - minMidi) / spanMidi) * plotH;
    const xForSec = (s) =>
      padL + (clampNumber(s, 0, totalSec, 0) / Math.max(0.2, totalSec)) * plotW;

    // A-B loop highlight region
    if (loopEnabled && loopEndSec > loopStartSec) {
      const lx0 = xForSec(loopStartSec);
      const lx1 = xForSec(loopEndSec);
      ctx.fillStyle = colorWithAlpha(tokens.accent, 0.08);
      ctx.fillRect(lx0, padT, Math.max(2, lx1 - lx0), plotH);
    }

    // Horizontal C/G pitch guide lines (sparse so labels never collide at 360px)
    ctx.font = `500 ${compact ? 10 : 11}px ${tokens.fontMono}`;
    ctx.textBaseline = "middle";
    let lastLabelY = Infinity;
    for (let m = Math.ceil(minMidi); m <= Math.floor(maxMidi); m++) {
      const pc = ((m % 12) + 12) % 12;
      if (pc !== 0 && pc !== 7) continue;
      const y = yForMidi(m);
      ctx.strokeStyle = pc === 0
        ? colorWithAlpha(tokens.borderStrong, 0.45)
        : colorWithAlpha(tokens.border, 0.6);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      if (Math.abs(y - lastLabelY) >= 16) {
        ctx.fillStyle = tokens.muted;
        ctx.textAlign = "right";
        ctx.fillText(midiToName(m), padL - 6, y);
        lastLabelY = y;
      }
    }

    // Time axis labels
    const tickCount = compact ? 4 : 6;
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= tickCount; i++) {
      const t = (i / tickCount) * totalSec;
      const x = xForSec(t);
      if (i > 0 && i < tickCount) {
        ctx.strokeStyle = colorWithAlpha(tokens.border, 0.45);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
      ctx.fillText(`${t.toFixed(1)}s`, x, padT + plotH + 5);
    }

    // Live mic rolling CREPE trail OR batch CREPE contour
    if (micActive && liveTunerTrail.length > 0) {
      ctx.lineWidth = 2.6;
      ctx.lineJoin = "round";
      const trailLen = liveTunerTrail.length;
      for (let i = 1; i < trailLen; i++) {
        const prev = liveTunerTrail[i - 1];
        const cur = liveTunerTrail[i];
        if (!prev.voiced || !cur.voiced) continue;
        const x0 = padL + ((i - 1) / Math.max(1, trailLen - 1)) * plotW;
        const x1 = padL + (i / Math.max(1, trailLen - 1)) * plotW;
        const y0 = yForMidi(clampNumber(prev.midiFloat, minMidi, maxMidi, minMidi));
        const y1 = yForMidi(clampNumber(cur.midiFloat, minMidi, maxMidi, minMidi));
        const absC = Math.abs(cur.cents);
        ctx.strokeStyle = absC <= 14 ? tokens.good : absC <= 28 ? tokens.warn : tokens.bad;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      pitchRibbonNote.textContent =
        "Live mic streaming through CREPE (~16 kHz) — hum or play a steady tone.";
    } else if (crepeResult && crepeResult.nFrames > 0) {
      const { f0, conf, times } = crepeResult;
      const n = Math.min(f0.length, conf.length, times.length);
      let prevPt = null;

      for (let i = 0; i < n; i++) {
        const c = conf[i];
        const hz = f0[i];
        if (c < 0.42 || !Number.isFinite(hz) || hz <= 20) {
          prevPt = null;
          continue;
        }
        const mf = freqToMidiFloat(hz);
        if (mf == null) {
          prevPt = null;
          continue;
        }
        const x = xForSec(times[i]);
        const y = yForMidi(clampNumber(mf, minMidi, maxMidi, minMidi));
        const cents = Math.abs((mf - Math.round(mf)) * 100);
        const segColor = cents <= 14 ? tokens.good : cents <= 28 ? tokens.warn : tokens.bad;

        if (prevPt && Math.abs(mf - prevPt.mf) < 5 && times[i] - prevPt.t < 0.12) {
          ctx.strokeStyle = colorWithAlpha(segColor, clampNumber(c, 0.35, 1, 0.8));
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.moveTo(prevPt.x, prevPt.y);
          ctx.lineTo(x, y);
          ctx.stroke();
        } else {
          ctx.fillStyle = colorWithAlpha(segColor, clampNumber(c, 0.4, 1, 0.8));
          ctx.beginPath();
          ctx.arc(x, y, 2, 0, Math.PI * 2);
          ctx.fill();
        }
        prevPt = { x, y, mf, t: times[i] };
      }

      pitchRibbonNote.textContent =
        `CREPE traced ${crepeSummary.voicedFrames}/${crepeSummary.totalFrames} voiced frames ` +
        `(median ${crepeSummary.medianNote}, ${
          crepeSummary.inTunePct ?? 0
        }% within ±15¢) — hover or scrub to inspect exact Hz.`;
    } else {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 ${compact ? 11 : 12}px ${tokens.fontBody}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        crepeReady
          ? "Click Run All / Trace CREPE to paint the cent-accurate f0 contour."
          : "Load CREPE below to display continuous pitch tracking.",
        padL + plotW / 2,
        padT + plotH / 2,
      );
      pitchRibbonNote.textContent =
        "Green = within ±14¢ · Amber = 15–28¢ · Red = >28¢ bend/deviation.";
    }

    // Playhead or hover reticle
    const cursorT = playheadSec >= 0 ? playheadSec : hoverPlayheadSec;
    if (cursorT >= 0 && cursorT <= totalSec) {
      const cx = xForSec(cursorT);
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + plotH);
      ctx.stroke();
    }

    // Crisp outer plot border
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
  }

  function drawPianoRollCanvas() {
    const rect = rollCanvas.getBoundingClientRect();
    const cssW = rect.width || 720;
    const compact = cssW < 460;
    const cssH = compact ? 230 : 264;
    const { ctx, w, h } = sizeCanvasHiDpi(rollCanvas, cssW, cssH);
    const tokens = resolveDesignTokens();

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, w, h);

    const pianoW = compact ? 36 : 48;
    const rulerH = 28;
    const padR = 12;
    const padB = 22;
    const plotX = pianoW;
    const plotY = rulerH;
    const plotW = Math.max(120, w - plotX - padR);
    const plotH = Math.max(100, h - plotY - padB);
    const totalSec = getCurrentDurationSec();

    const bounds = computePianoRollBounds(activeNotes, crepeResult, { confThreshold: 0.42 });
    const minMidi = bounds.minMidi;
    const maxMidi = bounds.maxMidi;
    const spanMidi = Math.max(1, maxMidi - minMidi + 1);
    const rowH = plotH / spanMidi;

    rollLayout = {
      plotX,
      plotY,
      plotW,
      plotH,
      rulerH,
      totalSec,
      minMidi,
      maxMidi,
      rowH,
    };

    const xForSec = (s) =>
      plotX + (clampNumber(s, 0, totalSec, 0) / Math.max(0.2, totalSec)) * plotW;

    // 1. Piano key rows + realistic two-tier white/black keyboard gutter (zero label overlap)
    const isBlack = (m) => [1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12);
    ctx.font = `600 ${compact ? 9 : 10}px ${tokens.fontMono}`;
    ctx.textBaseline = "middle";
    let lastKeyLabelY = -999;

    for (let m = maxMidi; m >= minMidi; m--) {
      const y = plotY + (maxMidi - m) * rowH;
      const blk = isBlack(m);
      ctx.fillStyle = blk ? colorWithAlpha(tokens.bgSecondary, 0.92) : tokens.bgRaised;
      ctx.fillRect(plotX, y, plotW, rowH);

      // Left keyboard key: white full-width, black key 58% width on left so C/F labels sit cleanly on right
      ctx.fillStyle = tokens.bgRaised;
      ctx.fillRect(0, y, pianoW - 1, Math.max(1, rowH - 0.5));
      if (blk) {
        ctx.fillStyle = colorWithAlpha(tokens.color, 0.84);
        ctx.fillRect(0, y + 0.5, Math.round(pianoW * 0.56), Math.max(1, rowH - 1));
      }
      ctx.strokeStyle = colorWithAlpha(tokens.border, 0.8);
      ctx.lineWidth = 0.75;
      ctx.beginPath();
      ctx.moveTo(0, y + rowH);
      ctx.lineTo(plotX + plotW, y + rowH);
      ctx.stroke();

      const pc = ((m % 12) + 12) % 12;
      if ((pc === 0 || (pc === 5 && rowH >= 13)) && y - lastKeyLabelY >= 15) {
        ctx.fillStyle = tokens.muted;
        ctx.textAlign = "right";
        ctx.fillText(midiToName(m), pianoW - 4, y + rowH / 2);
        lastKeyLabelY = y;
      }
    }

    // 2. Beat & Quantize gridlines
    const beatSec = 60 / clampNumber(bpm, 40, 240, 112);
    const gridDef = QUANTIZE_GRIDS.find((g) => g.id === quantizeGrid) || QUANTIZE_GRIDS[0];
    const subStep = gridDef.subdiv > 0 ? beatSec / gridDef.subdiv : beatSec;
    if (subStep >= 0.06) {
      for (let t = 0; t <= totalSec + 0.001; t += subStep) {
        const x = xForSec(t);
        const isBeat = Math.abs(t / beatSec - Math.round(t / beatSec)) < 0.04;
        ctx.strokeStyle = isBeat
          ? colorWithAlpha(tokens.borderStrong, 0.42)
          : colorWithAlpha(tokens.border, 0.42);
        ctx.lineWidth = isBeat ? 1 : 0.6;
        ctx.beginPath();
        ctx.moveTo(x, plotY);
        ctx.lineTo(x, plotY + plotH);
        ctx.stroke();
      }
    }

    // 3. Raw Basic Pitch activation heatmap glow ("See Inside" neural layer)
    if (bpResult && bpResult.frames > 0) {
      const { note, frames, keys, midiLow, frameSec } = bpResult;
      const cellW = Math.max(1.2, (frameSec / totalSec) * plotW);
      for (let f = 0; f < frames; f += 2) {
        const t = f * frameSec;
        if (t > totalSec) break;
        const x = xForSec(t);
        for (let k = 0; k < keys; k++) {
          const m = midiLow + k;
          if (m < minMidi || m > maxMidi) continue;
          const v = note[f * keys + k];
          if (v < 0.25) continue;
          const y = plotY + (maxMidi - m) * rowH;
          ctx.fillStyle = colorWithAlpha(tokens.accent, Math.min(0.28, v * 0.26));
          ctx.fillRect(x, y + 1, cellW * 2.1, Math.max(2, rowH - 2));
        }
      }
    }

    // 4. A-B Practice Loop window & Ruler handles
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(plotX, 0, plotW, rulerH);
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(w, rulerH);
    ctx.stroke();

    // Ruler labels (non-colliding spacing)
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 ${compact ? 9 : 10}px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const rulerTicks = compact ? 4 : 6;
    for (let i = 0; i <= rulerTicks; i++) {
      const t = (i / rulerTicks) * totalSec;
      const x = xForSec(t);
      if (i > 0 && i < rulerTicks) {
        ctx.fillText(`${t.toFixed(1)}s`, x, rulerH / 2);
      }
    }

    if (loopEnabled && loopEndSec > loopStartSec) {
      const ax = xForSec(loopStartSec);
      const bx = xForSec(loopEndSec);
      // Shade outside loop subtly
      ctx.fillStyle = colorWithAlpha(tokens.color, 0.05);
      if (ax > plotX) ctx.fillRect(plotX, plotY, ax - plotX, plotH);
      if (bx < plotX + plotW) ctx.fillRect(bx, plotY, plotX + plotW - bx, plotH);

      // Highlight loop bar in ruler
      ctx.fillStyle = colorWithAlpha(tokens.accent, 0.22);
      ctx.fillRect(ax, 3, Math.max(4, bx - ax), rulerH - 6);

      // A & B boundary lines
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ax, rulerH);
      ctx.lineTo(ax, plotY + plotH);
      ctx.moveTo(bx, rulerH);
      ctx.lineTo(bx, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draggable A and B handle pills (clamped so A/B never overlap!)
      const pillW = 20;
      const pillH = 20;
      const aDrawX = Math.max(plotX, Math.min(bx - pillW - 4, ax - pillW / 2));
      const bDrawX = Math.min(plotX + plotW - pillW, Math.max(aDrawX + pillW + 4, bx - pillW / 2));

      for (const [label, px] of [["A", aDrawX], ["B", bDrawX]]) {
        ctx.fillStyle = tokens.accent;
        drawRoundedRect(ctx, px, 4, pillW, pillH, 5);
        ctx.fill();
        ctx.fillStyle = tokens.accentInk;
        ctx.font = `700 11px ${tokens.fontMono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, px + pillW / 2, 14.5);
      }
    }

    // 5. Polyphonic MIDI Note Bars + CREPE Pitch-Bend Curves
    for (const n of activeNotes) {
      if (n.midi < minMidi || n.midi > maxMidi) continue;
      const x = xForSec(n.startSec);
      const nw = Math.max(7, (n.durSec / Math.max(0.2, totalSec)) * plotW);
      const y = plotY + (maxMidi - n.midi) * rowH + 1;
      const nh = Math.max(5, rowH - 2);
      const isSelected = n.id === selectedNoteId;
      const isPlayingNow = playheadSec >= n.startSec && playheadSec <= n.endSec;

      const baseColor = n.source === "manual"
        ? tokens.good
        : n.snappedFromMidi != null
        ? tokens.warn
        : tokens.accent;

      ctx.fillStyle = isSelected || isPlayingNow
        ? baseColor
        : colorWithAlpha(baseColor, clampNumber(0.52 + (n.conf || 0.7) * 0.42, 0.55, 0.94, 0.8));
      drawRoundedRect(ctx, x, y, nw, nh, Math.min(4, nh / 2));
      ctx.fill();

      ctx.strokeStyle = isSelected ? tokens.color : colorWithAlpha(tokens.bgRaised, 0.7);
      ctx.lineWidth = isSelected ? 2 : 0.9;
      ctx.stroke();

      // Overlay real CREPE pitch-bend curve inside/across the note bar
      if (usePitchBend && Array.isArray(n.pitchBendPoints) && n.pitchBendPoints.length >= 2) {
        ctx.strokeStyle = tokens.accentInk;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        n.pitchBendPoints.forEach((pt, idx) => {
          const px = x + pt.tNorm * nw;
          const py = y + nh / 2 - (pt.cents / 100) * rowH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }

      // Crisp note name inside wide bars (zero overlap!)
      if (nw >= 26 && nh >= 10) {
        ctx.fillStyle = tokens.accentInk;
        ctx.font = `600 ${Math.min(10, Math.max(8, nh - 2))}px ${tokens.fontMono}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(n.name, x + 4, y + nh / 2 + 0.5, nw - 7);
      }
    }

    // 6. Empty-state prompt if no notes yet
    if (activeNotes.length === 0) {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 ${compact ? 11 : 13}px ${tokens.fontBody}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        bpReady
          ? "Click Run All / Basic Pitch to transcribe polyphonic MIDI notes."
          : "Load Basic Pitch below — or switch to Draw Note to add notes.",
        plotX + plotW / 2,
        plotY + plotH / 2,
      );
    }

    // 7. Playhead / Scrub cursor
    const cursorT = playheadSec >= 0 ? playheadSec : hoverPlayheadSec;
    if (cursorT >= 0 && cursorT <= totalSec) {
      const cx = xForSec(cursorT);
      ctx.strokeStyle = tokens.bad;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx, rulerH);
      ctx.lineTo(cx, plotY + plotH);
      ctx.stroke();
    }

    // Bottom axis footer
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 ${compact ? 9 : 10}px ${tokens.fontMono}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(
      compact
        ? `Key ${detectedKey.label} · ${bpm} BPM`
        : `Key ${detectedKey.label} · ${bpm} BPM · ${
          quantizeGrid === "off" ? "Raw Timing" : `Quantized ${quantizeGrid}`
        } · ${scaleId === "chromatic" ? "Chromatic" : scaleId}`,
      plotX + 4,
      plotY + plotH + 5,
      plotW - 8,
    );

    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX, plotY, plotW, plotH);
  }

  function drawGuitarTabCanvas() {
    const rect = tabCanvas.getBoundingClientRect();
    const cssW = rect.width || 720;
    const compact = cssW < 460;
    const cssH = compact ? 152 : 168;
    const { ctx, w, h } = sizeCanvasHiDpi(tabCanvas, cssW, cssH);
    const tokens = resolveDesignTokens();

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, w, h);

    const padL = compact ? 32 : 42;
    const padR = 14;
    const padT = 18;
    const padB = 20;
    const plotW = Math.max(120, w - padL - padR);
    const plotH = Math.max(80, h - padT - padB);
    const totalSec = getCurrentDurationSec();
    const strStep = plotH / 5;
    const xForSec = (s) =>
      padL + (clampNumber(s, 0, totalSec, 0) / Math.max(0.2, totalSec)) * plotW;

    // A-B loop highlight
    if (loopEnabled && loopEndSec > loopStartSec) {
      const ax = xForSec(loopStartSec);
      const bx = xForSec(loopEndSec);
      ctx.fillStyle = colorWithAlpha(tokens.accent, 0.08);
      ctx.fillRect(ax, padT - 8, Math.max(2, bx - ax), plotH + 16);
    }

    // 6 Horizontal guitar strings
    ctx.font = `700 ${compact ? 11 : 12}px ${tokens.fontMono}`;
    ctx.textBaseline = "middle";
    for (let s = 0; s < 6; s++) {
      const y = padT + s * strStep;
      ctx.strokeStyle = colorWithAlpha(tokens.borderStrong, 0.5 + s * 0.08);
      ctx.lineWidth = 1 + s * 0.22;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = tokens.muted;
      ctx.textAlign = "right";
      ctx.fillText(GUITAR_STRINGS[s].name, padL - 9, y);
    }

    // Measure barlines
    const beatSec = 60 / clampNumber(bpm, 40, 240, 112);
    const barSec = beatSec * 4;
    if (barSec >= 0.4) {
      ctx.strokeStyle = colorWithAlpha(tokens.border, 0.85);
      ctx.lineWidth = 1;
      for (let t = barSec; t < totalSec; t += barSec) {
        const x = xForSec(t);
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
    }

    // Fret pills (saved for click hit-testing!)
    tabHitBoxes = [];
    const pillR = compact ? 9 : 10.5;
    ctx.font = `700 ${compact ? 10 : 11}px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (const t of activeTabNotes) {
      const x = clampNumber(xForSec(t.startSec), padL + pillR, padL + plotW - pillR, padL + pillR);
      const y = padT + t.stringIdx * strStep;
      const isSelected = t.id === selectedNoteId;
      const isPlayingNow = playheadSec >= t.startSec && playheadSec <= t.endSec;

      ctx.fillStyle = isSelected || isPlayingNow ? tokens.accent : tokens.bgSecondary;
      ctx.beginPath();
      ctx.arc(x, y, pillR, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = isSelected || isPlayingNow ? tokens.color : tokens.accent;
      ctx.lineWidth = isSelected ? 2 : 1.2;
      ctx.stroke();

      ctx.fillStyle = isSelected || isPlayingNow ? tokens.accentInk : tokens.color;
      ctx.fillText(String(t.fret), x, y + 0.5);

      tabHitBoxes.push({ id: t.id, midi: t.midi, meanCents: t.meanCents || 0, x, y, r: pillR + 4 });
    }

    if (activeTabNotes.length === 0) {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 ${compact ? 11 : 12}px ${tokens.fontBody}`;
      ctx.textAlign = "center";
      ctx.fillText(
        "6-String Guitar TAB populates automatically from Basic Pitch notes (frets 0–20).",
        padL + plotW / 2,
        padT + plotH / 2,
      );
    }

    // Playhead
    const cursorT = playheadSec >= 0 ? playheadSec : hoverPlayheadSec;
    if (cursorT >= 0 && cursorT <= totalSec) {
      const cx = xForSec(cursorT);
      ctx.strokeStyle = tokens.bad;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, padT - 6);
      ctx.lineTo(cx, padT + plotH + 6);
      ctx.stroke();
    }
  }

  function drawAllCanvases() {
    drawPitchRibbonCanvas();
    drawPianoRollCanvas();
    drawGuitarTabCanvas();
  }

  // ── 8. Coordinated 3-Stage Inference Pipeline (Promise.allSettled + Decoupled disposeSeq) ─────

  function drainPendingReadyRerun() {
    if (!pendingReadyRerun || anyBusy() || micLocked() || !currentSource) return;
    pendingReadyRerun = false;
    const needBp = bpReady && bpClient.ready && !bpResult;
    const needCrepe = crepeReady && crepeClient.ready && !crepeResult;
    const needGenre = genreReady && genreClient.ready && !genreResult;
    const neededCount = Number(needBp) + Number(needCrepe) + Number(needGenre);
    if (neededCount > 1) {
      void runPipeline({ mode: "auto" });
    } else if (needBp) {
      void runPipeline({ mode: "bp-only" });
    } else if (needCrepe) {
      void runPipeline({ mode: "crepe-only" });
    } else if (needGenre) {
      void runPipeline({ mode: "genre-only" });
    }
  }

  async function runPipeline({ mode = "auto" } = {}) {
    if (!currentSource || micLocked()) return;

    const wantBp = (mode === "auto" || mode === "bp-only") && bpReady && bpClient.ready;
    const wantCrepe = (mode === "auto" || mode === "crepe-only") && crepeReady && crepeClient.ready;
    const wantGenre = (mode === "auto" || mode === "genre-only") && genreReady && genreClient.ready;
    if (!wantBp && !wantCrepe && !wantGenre) return;

    const myRun = ++runSeq;
    const snapSource = currentSource;
    const bpSeq0 = bpClient.disposeSeq;
    const crepeSeq0 = crepeClient.disposeSeq;
    const genreSeq0 = genreClient.disposeSeq;

    if (wantBp) bpActiveRunId = myRun;
    if (wantCrepe) crepeActiveRunId = myRun;
    if (wantGenre) genreActiveRunId = myRun;
    syncControls();

    const activeNames = [
      wantBp ? "Basic Pitch" : null,
      wantCrepe ? "CREPE" : null,
      wantGenre ? "DistilHuBERT Genre" : null,
    ].filter(Boolean);
    setStatus(`Running ${activeNames.join(" + ")} off the main thread on "${snapSource.label}"…`);

    const bpTask = wantBp ? bpClient.transcribe(snapSource.pcm22k) : Promise.resolve(null);
    const crepeTask = wantCrepe
      ? crepeClient.traceClip(snapSource.pcm16k, { hopMs: 16 })
      : Promise.resolve(null);
    const genreTask = wantGenre
      ? genreClient.classify(snapSource.pcm16k, 10)
      : Promise.resolve(null);

    const [bpSettled, crepeSettled, genreSettled] = await Promise.allSettled([
      bpTask,
      crepeTask,
      genreTask,
    ]);

    // Only clear a stage's busy lock if this run is still that stage's active owner
    if (wantBp && bpActiveRunId === myRun) bpActiveRunId = 0;
    if (wantCrepe && crepeActiveRunId === myRun) crepeActiveRunId = 0;
    if (wantGenre && genreActiveRunId === myRun) genreActiveRunId = 0;

    if (myRun !== runSeq || currentSource !== snapSource) {
      syncControls();
      return;
    }

    const bpDisposed = bpClient.disposeSeq !== bpSeq0;
    const crepeDisposed = crepeClient.disposeSeq !== crepeSeq0;
    const genreDisposed = genreClient.disposeSeq !== genreSeq0;

    let bpErr = null;
    let crepeErr = null;
    let genreErr = null;

    if (wantBp) {
      if (bpSettled.status === "fulfilled" && bpSettled.value && !bpDisposed) {
        bpResult = bpSettled.value;
      } else if (
        bpSettled.status === "rejected" && !isDisposedError(bpSettled.reason) && !bpDisposed
      ) {
        bpErr = bpSettled.reason;
      }
    }

    if (wantCrepe) {
      if (crepeSettled.status === "fulfilled" && crepeSettled.value && !crepeDisposed) {
        crepeResult = crepeSettled.value;
      } else if (
        crepeSettled.status === "rejected" && !isDisposedError(crepeSettled.reason) &&
        !crepeDisposed
      ) {
        crepeErr = crepeSettled.reason;
      }
    }

    if (wantGenre) {
      if (genreSettled.status === "fulfilled" && genreSettled.value && !genreDisposed) {
        genreResult = genreSettled.value;
      } else if (
        genreSettled.status === "rejected" && !isDisposedError(genreSettled.reason) &&
        !genreDisposed
      ) {
        genreErr = genreSettled.reason;
      }
    }

    rebuildMusicalState({ preserveLoop: false });

    // Surface real errors honestly, NEVER flash .status.err on intentional Release from memory!
    if (bpErr || crepeErr || genreErr) {
      const errs = [
        bpErr ? `Basic Pitch: ${bpErr.message || bpErr}` : null,
        crepeErr ? `CREPE: ${crepeErr.message || crepeErr}` : null,
        genreErr ? `DistilHuBERT Genre: ${genreErr.message || genreErr}` : null,
      ].filter(Boolean);
      setStatus(`${errs.join(" · ")}. Reload the affected model below to retry.`, "err");
      drainPendingReadyRerun();
      return;
    }

    const doneBits = [];
    if (wantBp && bpResult && !bpDisposed) {
      doneBits.push(`Basic Pitch ${bpResult.ms} ms (${activeNotes.length} notes)`);
    }
    if (wantCrepe && crepeResult && !crepeDisposed) {
      doneBits.push(`CREPE ${crepeResult.ms} ms (${crepeSummary.voicedFrames} frames)`);
    }
    if (wantGenre && genreResult && !genreDisposed) {
      doneBits.push(`Genre ${genreResult.ms} ms (${genreMatch.genreLabel})`);
    }

    const releasedBits = [];
    if (wantBp && bpDisposed) releasedBits.push("Stage 1 Basic Pitch released mid-run");
    if (wantCrepe && crepeDisposed) releasedBits.push("Stage 2 CREPE released mid-run");
    if (wantGenre && genreDisposed) releasedBits.push("Stage 3 DistilHuBERT released mid-run");

    if (releasedBits.length > 0) {
      const kept = doneBits.length ? `Preserved ${doneBits.join(" · ")}; ` : "";
      setStatus(`${kept}${releasedBits.join(" and ")}.`, "");
      drainPendingReadyRerun();
      return;
    }

    setStatus(`Studio ready (${doneBits.join(" + ")} · 0 bytes uploaded).`, "ok");

    // Pick up any companion stage that finished downloading/auto-init while this run was in-flight
    drainPendingReadyRerun();
  }

  // ── 9. Clip Loading (Presets, Tracked WAVs, Upload, Live Mic) ─────────────────────────────────

  function setLoadedSource(src, { autoRun = true } = {}) {
    micGuard.abort();
    transport.stop();
    playheadSec = -1;
    hoverPlayheadSec = -1;
    runSeq++;
    bpActiveRunId = 0;
    crepeActiveRunId = 0;
    genreActiveRunId = 0;
    bpResult = null;
    crepeResult = null;
    genreResult = null;
    resetManualEdits();
    manualVoiceOverride = false;

    currentSource = src;
    bpm = clampNumber(src.defaultBpm || 112, 60, 180, 112);
    bpmInput.value = String(bpm);
    voiceId = src.defaultVoice || "rhodes";
    voiceSelect.value = voiceId;
    loopStartSec = 0;
    loopEndSec = +src.durationSec.toFixed(2);

    if (sourceAudioUrl) URL.revokeObjectURL(sourceAudioUrl);
    const wavBytes = encodeWavPcm16(src.pcm22k, BASIC_PITCH_SR);
    sourceAudioUrl = URL.createObjectURL(new Blob([wavBytes], { type: "audio/wav" }));
    sourcePlayer.src = sourceAudioUrl;

    clipCaption.textContent = `${src.label} · ${src.durationSec.toFixed(2)} s · local`;

    rebuildMusicalState({ preserveLoop: false });

    if (autoRun && (bpReady || crepeReady || genreReady)) {
      void runPipeline({ mode: "auto" });
    }
  }

  async function selectPreset(presetId, { autoRun = true } = {}) {
    const preset = getPresetById(presetId);
    const mySample = ++sampleSeq;

    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      const active = btn.dataset.preset === preset.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    if (preset.kind === "synth") {
      const { pcm22k, pcm16k, durationSec } = synthPresetAudio(preset.id);
      if (mySample !== sampleSeq) return;
      setLoadedSource(
        {
          id: preset.id,
          label: preset.label,
          kind: "synth",
          pcm22k,
          pcm16k,
          durationSec,
          defaultBpm: preset.bpm,
          defaultVoice: preset.defaultVoice,
        },
        { autoRun },
      );
      return;
    }

    // Reused tracked WAV from ../../models/music-genre-classification/
    setStatus(`Decoding tracked sample "${preset.label}" locally…`);
    try {
      const res = await fetch(preset.wavPath);
      if (!res.ok) throw new Error(`HTTP ${res.status} loading ${preset.wavPath}`);
      const ab = await res.arrayBuffer();
      const decoded = await decodeAudioBufferToDualRates(ab);
      if (mySample !== sampleSeq) return;
      setLoadedSource(
        {
          id: preset.id,
          label: preset.label,
          kind: "tracked-wav",
          pcm22k: decoded.pcm22k,
          pcm16k: decoded.pcm16k,
          durationSec: decoded.durationSec,
          defaultBpm: preset.bpm,
          defaultVoice: preset.defaultVoice,
        },
        { autoRun },
      );
    } catch (err) {
      if (mySample !== sampleSeq) return;
      setStatus(`Could not load sample "${preset.label}": ${err?.message || err}`, "err");
    }
  }

  async function handleUploadFile(file) {
    if (!file || anyBusy() || micLocked()) return;
    const mySample = ++sampleSeq;
    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      btn.classList.remove("active");
      btn.setAttribute("aria-pressed", "false");
    }
    setStatus(`Decoding "${file.name}" locally to 22.05 kHz & 16 kHz…`);
    try {
      const ab = await file.arrayBuffer();
      const decoded = await decodeAudioBufferToDualRates(ab);
      if (mySample !== sampleSeq) return;
      const trimMsg = decoded.trimmed ? ` (trimmed to ${MAX_CLIP_SECONDS}s)` : "";
      setLoadedSource(
        {
          id: file.name.replace(/\.[^.]+$/, ""),
          label: `${file.name}${trimMsg}`,
          kind: "upload",
          pcm22k: decoded.pcm22k,
          pcm16k: decoded.pcm16k,
          durationSec: decoded.durationSec,
          defaultBpm: 112,
          defaultVoice: voiceId,
        },
        { autoRun: true },
      );
      if (!(bpReady || crepeReady || genreReady)) {
        setStatus(
          `Decoded "${file.name}" (${
            decoded.durationSec.toFixed(1)
          }s). Load the music models in Engine & Local Models below to analyse.`,
          "ok",
        );
      }
    } catch (err) {
      setStatus(`Could not decode audio file "${file.name}": ${err?.message || err}`, "err");
    }
  }

  // Live microphone hum/play capture with real-time CREPE chromatic tuner
  async function stopLiveMic({ transcribe = true } = {}) {
    micGuard.abort();
    clearInterval(micStreamTimer);
    clearTimeout(micStopTimer);
    micStreamTimer = null;
    micStopTimer = null;

    const wasActive = micActive;
    micActive = false;

    try {
      micNode?.disconnect();
    } catch { /* ignore */ }
    micNode = null;
    const nativeSr = micCtx?.sampleRate || 48000;
    try {
      await micCtx?.close();
    } catch { /* ignore */ }
    micCtx = null;
    if (micStream) {
      for (const track of micStream.getTracks()) {
        try {
          track.stop();
        } catch { /* ignore */ }
      }
      micStream = null;
    }

    micBtn.textContent = "Hum / Play Mic (Live Tuner)";
    micBtn.classList.remove("active");
    syncControls();

    const capturedChunks = micChunks;
    micChunks = [];
    if (!wasActive) return;

    const totalSamples = capturedChunks.reduce((sum, c) => sum + c.length, 0);
    if (!transcribe || totalSamples < nativeSr * 0.25) {
      if (transcribe) {
        setStatus("Recording was too short (<0.25 s) — try humming for 2–6 seconds.", "");
      }
      drawPitchRibbonCanvas();
      return;
    }

    const rawMono = new Float32Array(totalSamples);
    let off = 0;
    for (const c of capturedChunks) {
      rawMono.set(c, off);
      off += c.length;
    }

    const maxNative = Math.round(MAX_CLIP_SECONDS * nativeSr);
    const trimmedRaw = rawMono.length > maxNative ? rawMono.subarray(0, maxNative) : rawMono;
    const pcm22k = resampleLinear(trimmedRaw, nativeSr, BASIC_PITCH_SR);
    const pcm16k = resampleLinear(trimmedRaw, nativeSr, CREPE_SR);

    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      btn.classList.remove("active");
      btn.setAttribute("aria-pressed", "false");
    }

    setLoadedSource(
      {
        id: "mic-take",
        label: "Live Mic Take",
        kind: "microphone",
        pcm22k,
        pcm16k,
        durationSec: pcm22k.length / BASIC_PITCH_SR,
        defaultBpm: bpm,
        defaultVoice: voiceId,
      },
      { autoRun: true },
    );
  }

  async function startLiveMic() {
    if (anyBusy() || micLocked()) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus(
        "Microphone capture is unavailable in this browser or context (requires HTTPS/localhost).",
        "err",
      );
      return;
    }
    transport.stop();
    let acquiredStream = null;
    let acquiredCtx = null;
    micBtn.textContent = "Requesting mic…";
    try {
      const acquirePromise = micGuard.acquire({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      syncControls();
      const res = await acquirePromise;
      if (!res.ok || !res.stream) {
        micBtn.textContent = "Hum / Play Mic (Live Tuner)";
        syncControls();
        return;
      }
      acquiredStream = res.stream;
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      acquiredCtx = new AC();
      const source = acquiredCtx.createMediaStreamSource(acquiredStream);
      const nativeSr = acquiredCtx.sampleRate || 48000;
      const proc = acquiredCtx.createScriptProcessor(2048, 1, 1);

      if (res.gen !== micGuard.gen) {
        for (const track of acquiredStream.getTracks()) {
          try {
            track.stop();
          } catch { /* ignore */ }
        }
        try {
          await acquiredCtx.close();
        } catch { /* ignore */ }
        micBtn.textContent = "Hum / Play Mic (Live Tuner)";
        syncControls();
        return;
      }

      micStream = acquiredStream;
      micCtx = acquiredCtx;
      micChunks = [];
      micRing = new Float32Array(2048);
      micRingFilled = 0;
      liveTunerTrail = [];

      proc.onaudioprocess = (ev) => {
        if (!micActive) return;
        const ch = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch.length);
        copy.set(ch);
        micChunks.push(copy);

        // Downsample chunk into 16 kHz rolling ring buffer for real-time CREPE tuner
        const chunk16k = resampleLinear(copy, nativeSr, CREPE_SR);
        if (chunk16k.length >= micRing.length) {
          micRing.set(chunk16k.subarray(chunk16k.length - micRing.length));
          micRingFilled = micRing.length;
        } else {
          micRing.copyWithin(0, chunk16k.length);
          micRing.set(chunk16k, micRing.length - chunk16k.length);
          micRingFilled = Math.min(micRing.length, micRingFilled + chunk16k.length);
        }
      };

      const silentGain = micCtx.createGain();
      silentGain.gain.value = 0;
      source.connect(proc);
      proc.connect(silentGain);
      silentGain.connect(micCtx.destination);
      micNode = proc;
      micActive = true;

      micBtn.textContent = "Stop Mic & Transcribe";
      micBtn.classList.add("active");
      syncControls();
      setStatus(
        crepeReady
          ? "Listening live (CREPE chromatic tuner active — auto-stops at 10 s)…"
          : "Recording from microphone (initialise CREPE for live tuner needle; auto-stops at 10 s)…",
      );

      micStreamTimer = setInterval(async () => {
        if (
          !micActive || !crepeReady || !crepeClient.ready || crepeClient.isBusy() ||
          micRingFilled < 1024
        ) return;
        try {
          const resStream = await crepeClient.streamWindow(micRing.subarray(micRing.length - 1024));
          if (!micActive) return;
          const info = freqToPitchInfo(resStream.f0);
          updateTunerDisplay(info, resStream.conf, "Live Mic");
          liveTunerTrail.push({
            voiced: resStream.conf >= 0.45 && info.midiFloat != null,
            midiFloat: info.midiFloat || 60,
            cents: info.cents || 0,
          });
          if (liveTunerTrail.length > 72) liveTunerTrail.shift();
          drawPitchRibbonCanvas();
        } catch { /* ignore dropped stream window on release */ }
      }, 95);

      micStopTimer = setTimeout(() => {
        if (micActive) void stopLiveMic({ transcribe: true });
      }, 10000);
    } catch (err) {
      micActive = false;
      micChunks = [];
      for (const track of acquiredStream?.getTracks?.() || []) {
        try {
          track.stop();
        } catch { /* ignore */ }
      }
      if (acquiredCtx) {
        try {
          await acquiredCtx.close();
        } catch { /* ignore */ }
      }
      micStream = null;
      micCtx = null;
      micNode = null;
      micBtn.textContent = "Hum / Play Mic (Live Tuner)";
      micBtn.classList.remove("active");
      syncControls();
      setStatus(`Microphone unavailable or permission denied: ${err?.message || err}`, "err");
    }
  }

  // ── 10. Build Preset Strip & Control Wiring (ZERO innerHTML) ──────────────────────────────────

  for (const preset of STUDIO_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", String(preset.id === STUDIO_PRESETS[0].id));
    btn.title = preset.description;

    const strong = document.createElement("strong");
    strong.textContent = preset.label;
    const sub = document.createElement("span");
    sub.textContent = `${preset.category} · ${preset.bpm} BPM`;
    btn.append(strong, sub);

    btn.addEventListener("click", () => {
      if (anyBusy() || micLocked()) return;
      void selectPreset(preset.id, { autoRun: bpReady || crepeReady || genreReady });
    });
    presetStrip.append(btn);
  }

  for (const p of Object.values(EXTRACTION_PROFILES)) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.label} (onset ${p.onsetThresh.toFixed(2)})`;
    profileSelect.append(opt);
  }
  profileSelect.value = profileId;

  for (const g of QUANTIZE_GRIDS) {
    const opt = document.createElement("option");
    opt.value = g.id;
    opt.textContent = g.label;
    gridSelect.append(opt);
  }
  gridSelect.value = quantizeGrid;

  for (const s of SCALE_DEFINITIONS) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.label;
    scaleSelect.append(opt);
  }
  scaleSelect.value = scaleId;

  const autoRootOpt = document.createElement("option");
  autoRootOpt.value = "auto";
  autoRootOpt.textContent = "Auto (Detected Key)";
  rootSelect.append(autoRootOpt);
  NOTE_NAMES_SHARP.forEach((name, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = name;
    rootSelect.append(opt);
  });
  rootSelect.value = keyRootMode;

  for (const v of SYNTH_VOICES) {
    const opt = document.createElement("option");
    opt.value = v.id;
    opt.textContent = v.label;
    voiceSelect.append(opt);
  }
  voiceSelect.value = voiceId;

  async function ensureModelsAndRun(mode) {
    const bpUp = bpReady && bpClient.ready;
    const crepeUp = crepeReady && crepeClient.ready;
    const genreUp = genreReady && genreClient.ready;
    const readyNow = mode === "bp-only"
      ? bpUp
      : mode === "crepe-only"
      ? crepeUp
      : mode === "genre-only"
      ? genreUp
      : bpUp || crepeUp || genreUp;
    if (readyNow) {
      await runPipeline({ mode });
      return;
    }
    pendingRunMode = mode;
    if (mode === "bp-only" && stageLoaders.bp?.triggerPrimaryAction) {
      setStatus(`Downloading & initialising Basic Pitch (~${BASIC_PITCH_SIZE_MB} MB) locally…`);
      syncControls();
      await stageLoaders.bp.triggerPrimaryAction();
      return;
    }
    if (mode === "crepe-only" && stageLoaders.crepe?.triggerPrimaryAction) {
      setStatus(`Downloading & initialising CREPE (~${CREPE_SIZE_MB} MB) locally…`);
      syncControls();
      await stageLoaders.crepe.triggerPrimaryAction();
      return;
    }
    if (mode === "genre-only" && stageLoaders.genre?.triggerPrimaryAction) {
      setStatus(`Downloading & initialising DistilHuBERT Genre (~${GENRE_SIZE_MB} MB) locally…`);
      syncControls();
      await stageLoaders.genre.triggerPrimaryAction();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      setStatus(
        `Downloading & initialising local music models (~${TOTAL_CORE_SIZE_MB} MB) — 100% on-device…`,
      );
      syncControls();
      await packBar.triggerPrimaryAction();
    }
  }

  // Stage run & capture actions
  runAllBtn.addEventListener("click", () => void ensureModelsAndRun("auto"));
  runBpBtn.addEventListener("click", () => void ensureModelsAndRun("bp-only"));
  runCrepeBtn.addEventListener("click", () => void ensureModelsAndRun("crepe-only"));
  runGenreBtn.addEventListener("click", () => void ensureModelsAndRun("genre-only"));

  uploadBtn.addEventListener("click", () => {
    if (!anyBusy() && !micLocked()) fileInput.click();
  });
  fileInput.addEventListener("change", async () => {
    const f = fileInput.files?.[0];
    fileInput.value = "";
    if (f) await handleUploadFile(f);
  });
  micBtn.addEventListener("click", () => {
    if (micActive) void stopLiveMic({ transcribe: true });
    else if (!micGuard.starting) void startLiveMic();
  });

  // Musical controls (0 ms instant client-side updates)
  profileSelect.addEventListener("change", () => {
    profileId = profileSelect.value;
    rebuildMusicalState({ preserveLoop: true });
  });
  gridSelect.addEventListener("change", () => {
    quantizeGrid = gridSelect.value;
    rebuildMusicalState({ preserveLoop: true });
  });
  scaleSelect.addEventListener("change", () => {
    scaleId = scaleSelect.value;
    rebuildMusicalState({ preserveLoop: true });
  });
  rootSelect.addEventListener("change", () => {
    keyRootMode = rootSelect.value;
    rebuildMusicalState({ preserveLoop: true });
  });
  voiceSelect.addEventListener("change", () => {
    voiceId = voiceSelect.value;
    manualVoiceOverride = true;
    rebuildMusicalState({ preserveLoop: true });
  });

  bpmInput.addEventListener("input", () => {
    bpm = clampNumber(Number(bpmInput.value), 60, 180, 112);
    rebuildMusicalState({ preserveLoop: true });
  });
  snapEstBpmBtn.addEventListener("click", () => {
    bpm = clampNumber(estimatedTempo.bpm, 60, 180, 112);
    bpmInput.value = String(bpm);
    rebuildMusicalState({ preserveLoop: true });
    setStatus(`Snapped studio tempo to estimated ${bpm} BPM.`, "ok");
  });

  speedInput.addEventListener("input", () => {
    playbackRate = clampNumber(Number(speedInput.value), 0.5, 1.5, 1.0);
    syncControls();
  });
  for (const btn of document.querySelectorAll("[data-speed]")) {
    btn.addEventListener("click", () => {
      playbackRate = clampNumber(Number(btn.dataset.speed), 0.5, 1.5, 1.0);
      speedInput.value = playbackRate.toFixed(2);
      syncControls();
    });
  }

  loopStartInput.addEventListener("input", () => {
    const totalSec = getCurrentDurationSec();
    const val = clampNumber(Number(loopStartInput.value), 0, Math.max(0, loopEndSec - 0.2), 0);
    loopStartSec = +val.toFixed(2);
    loopStartInput.value = loopStartSec.toFixed(2);
    loopEnabled = true;
    syncControls();
    drawAllCanvases();
  });
  loopEndInput.addEventListener("input", () => {
    const totalSec = getCurrentDurationSec();
    const val = clampNumber(
      Number(loopEndInput.value),
      Math.min(totalSec, loopStartSec + 0.2),
      totalSec,
      totalSec,
    );
    loopEndSec = +val.toFixed(2);
    loopEndInput.value = loopEndSec.toFixed(2);
    loopEnabled = true;
    syncControls();
    drawAllCanvases();
  });
  resetLoopBtn.addEventListener("click", () => {
    loopStartSec = 0;
    loopEndSec = +getCurrentDurationSec().toFixed(2);
    loopStartInput.value = "0";
    loopEndInput.value = loopEndSec.toFixed(2);
    syncControls();
    drawAllCanvases();
  });

  loopToggleBtn.addEventListener("click", () => {
    loopEnabled = !loopEnabled;
    syncControls();
    drawAllCanvases();
  });
  metroToggleBtn.addEventListener("click", () => {
    metronomeEnabled = !metronomeEnabled;
    syncControls();
  });
  pitchBendToggle.addEventListener("click", () => {
    usePitchBend = !usePitchBend;
    rebuildMusicalState({ preserveLoop: true });
  });

  // Note editing tools
  toolSelectBtn.addEventListener("click", () => {
    editTool = "select";
    syncControls();
  });
  toolDrawBtn.addEventListener("click", () => {
    editTool = "draw";
    syncControls();
  });

  function transposeSelected(delta) {
    if (!selectedNoteId) return;
    const prev = pitchOverrides.get(selectedNoteId) || 0;
    pitchOverrides.set(selectedNoteId, prev + delta);
    rebuildMusicalState({ preserveLoop: true });
    const updated = activeNotes.find((n) => n.id === selectedNoteId);
    if (updated) transport.auditionNote(updated.midi, { voiceId });
  }

  function deleteSelected() {
    if (!selectedNoteId) return;
    deletedNoteIds.add(selectedNoteId);
    selectedNoteId = null;
    rebuildMusicalState({ preserveLoop: true });
  }

  transposeUpBtn.addEventListener("click", () => transposeSelected(1));
  transposeDownBtn.addEventListener("click", () => transposeSelected(-1));
  deleteNoteBtn.addEventListener("click", () => deleteSelected());
  resetEditsBtn.addEventListener("click", () => {
    resetManualEdits();
    rebuildMusicalState({ preserveLoop: true });
    setStatus("Restored original Basic Pitch neural transcription notes.", "ok");
  });

  // Play / Stop transport
  playBtn.addEventListener("click", () => {
    if (transport.playing) {
      transport.stop();
      playheadSec = -1;
      syncControls();
      renderChordStrip();
      drawAllCanvases();
      return;
    }
    if (!activeNotes.length) return;
    transport.play({
      notes: activeNotes,
      totalSec: getCurrentDurationSec(),
      voiceId,
      rate: playbackRate,
      bpm,
      loopEnabled,
      loopStartSec,
      loopEndSec,
      metronome: metronomeEnabled,
      usePitchBend,
      onTime: (sec) => {
        playheadSec = sec;
        if (sec >= 0) {
          const sample = sampleCrepeAtTime(sec);
          if (sample) updateTunerDisplay(sample.info, sample.conf, "Playback");
        }
        renderChordStrip();
        drawAllCanvases();
      },
      onEnd: () => {
        playheadSec = -1;
        syncControls();
        renderChordStrip();
        drawAllCanvases();
      },
    });
    syncControls();
  });

  // ── 11. Interactive Canvas Pointer & Keyboard Gestures ────────────────────────────────────────

  function addManualNoteAt(midi, startSec) {
    const dur = Math.max(0.18, (60 / bpm) * 0.5);
    const id = `manual-${Date.now()}-${manualAddedNotes.length + 1}`;
    const note = {
      id,
      midi,
      rawMidi: midi,
      name: midiToName(midi),
      startSec: +startSec.toFixed(3),
      rawStartSec: +startSec.toFixed(3),
      durSec: +dur.toFixed(3),
      rawDurSec: +dur.toFixed(3),
      endSec: +(startSec + dur).toFixed(3),
      conf: 0.92,
      velocity: 102,
      source: "manual",
      pitchBendPoints: [],
      meanCents: null,
      maxBendCents: 0,
    };
    manualAddedNotes.push(note);
    selectedNoteId = id;
    rebuildMusicalState({ preserveLoop: true });
    transport.auditionNote(midi, { voiceId });
  }

  rollCanvas.addEventListener("pointerdown", (e) => {
    if (!rollLayout) return;
    const rect = rollCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    // Check ruler A/B practice loop handles first
    if (y <= rollLayout.rulerH + 4 && x >= rollLayout.plotX) {
      const ax = rollLayout.plotX + (loopStartSec / rollLayout.totalSec) * rollLayout.plotW;
      const bx = rollLayout.plotX + (loopEndSec / rollLayout.totalSec) * rollLayout.plotW;
      draggingHandle = Math.abs(x - ax) <= Math.abs(x - bx) ? "a" : "b";
      loopEnabled = true;
      rollCanvas.setPointerCapture?.(e.pointerId);
      return;
    }

    const hit = hitTestPianoRollNote(activeNotes, x, y, rollLayout);
    if (hit) {
      selectedNoteId = hit.id;
      transport.auditionNote(hit.midi, { voiceId, cents: hit.meanCents || 0 });
      renderNoteInspectorAndRail();
      syncControls();
      drawAllCanvases();
      return;
    }

    if (editTool === "draw") {
      const slot = canvasPointToNoteSlot(x, y, rollLayout);
      if (slot) addManualNoteAt(slot.midi, slot.startSec);
    } else {
      selectedNoteId = null;
      renderNoteInspectorAndRail();
      syncControls();
      drawAllCanvases();
    }
  });

  rollCanvas.addEventListener("dblclick", (e) => {
    if (!rollLayout) return;
    const rect = rollCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (hitTestPianoRollNote(activeNotes, x, y, rollLayout)) return;
    const slot = canvasPointToNoteSlot(x, y, rollLayout);
    if (slot) addManualNoteAt(slot.midi, slot.startSec);
  });

  rollCanvas.addEventListener("pointermove", (e) => {
    if (!rollLayout) return;
    const rect = rollCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const sec = clampNumber(
      ((x - rollLayout.plotX) / Math.max(1, rollLayout.plotW)) * rollLayout.totalSec,
      0,
      rollLayout.totalSec,
      0,
    );

    if (draggingHandle) {
      if (draggingHandle === "a") {
        loopStartSec = +clampNumber(sec, 0, Math.max(0, loopEndSec - 0.2), 0).toFixed(2);
        loopStartInput.value = loopStartSec.toFixed(2);
      } else {
        loopEndSec = +clampNumber(
          sec,
          Math.min(rollLayout.totalSec, loopStartSec + 0.2),
          rollLayout.totalSec,
          rollLayout.totalSec,
        ).toFixed(2);
        loopEndInput.value = loopEndSec.toFixed(2);
      }
      syncControls();
      drawAllCanvases();
      return;
    }

    if (x >= rollLayout.plotX && x <= rollLayout.plotX + rollLayout.plotW) {
      hoverPlayheadSec = sec;
      const sample = sampleCrepeAtTime(sec);
      if (sample && playheadSec < 0 && !micActive) {
        updateTunerDisplay(sample.info, sample.conf, "Scrub");
      }
      drawAllCanvases();
    }
  });

  const endHandleDrag = () => {
    draggingHandle = null;
  };
  rollCanvas.addEventListener("pointerup", endHandleDrag);
  rollCanvas.addEventListener("pointercancel", endHandleDrag);
  rollCanvas.addEventListener("pointerleave", () => {
    draggingHandle = null;
    hoverPlayheadSec = -1;
    drawAllCanvases();
  });

  // Keyboard navigation on Piano Roll canvas (WCAG AA full keyboard operability)
  rollCanvas.addEventListener("keydown", (e) => {
    if (e.key === " ") {
      e.preventDefault();
      playBtn.click();
      return;
    }
    if (e.key === "Delete" || e.key === "Backspace") {
      if (selectedNoteId) {
        e.preventDefault();
        deleteSelected();
      }
      return;
    }
    if (e.key === "ArrowUp" && selectedNoteId) {
      e.preventDefault();
      transposeSelected(1);
      return;
    }
    if (e.key === "ArrowDown" && selectedNoteId) {
      e.preventDefault();
      transposeSelected(-1);
      return;
    }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if (!activeNotes.length) return;
      e.preventDefault();
      const idx = activeNotes.findIndex((n) => n.id === selectedNoteId);
      const nextIdx = e.key === "ArrowRight"
        ? (idx < 0 ? 0 : (idx + 1) % activeNotes.length)
        : (idx <= 0 ? activeNotes.length - 1 : idx - 1);
      const target = activeNotes[nextIdx];
      selectedNoteId = target.id;
      transport.auditionNote(target.midi, { voiceId, cents: target.meanCents || 0 });
      renderNoteInspectorAndRail();
      syncControls();
      drawAllCanvases();
    }
  });

  // Hover scrub on CREPE Pitch Ribbon updates Chromatic Tuner live
  pitchCanvas.addEventListener("pointermove", (e) => {
    if (micActive) return;
    const rect = pitchCanvas.getBoundingClientRect();
    const padL = rect.width < 460 ? 36 : 46;
    const padR = rect.width < 460 ? 18 : 16;
    const plotW = Math.max(80, rect.width - padL - padR);
    const totalSec = getCurrentDurationSec();
    const sec = clampNumber(((e.clientX - rect.left - padL) / plotW) * totalSec, 0, totalSec, 0);
    hoverPlayheadSec = sec;
    const sample = sampleCrepeAtTime(sec);
    if (sample) updateTunerDisplay(sample.info, sample.conf, "CREPE Scrub");
    drawAllCanvases();
  });
  pitchCanvas.addEventListener("pointerleave", () => {
    hoverPlayheadSec = -1;
    drawAllCanvases();
  });

  // Click on Guitar TAB fret circles selects & auditions the note
  tabCanvas.addEventListener("click", (e) => {
    const rect = tabCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    for (const box of tabHitBoxes) {
      const dx = x - box.x;
      const dy = y - box.y;
      if (dx * dx + dy * dy <= box.r * box.r) {
        selectedNoteId = box.id;
        transport.auditionNote(box.midi, { voiceId, cents: box.meanCents });
        renderNoteInspectorAndRail();
        syncControls();
        drawAllCanvases();
        return;
      }
    }
  });

  // ── 12. Progressive Web MIDI API & Snapshot-Aligned Exports ───────────────────────────────────

  function refreshMidiPortSelect(outputs) {
    midiPortSelect.replaceChildren();
    if (!outputs || outputs.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No hardware MIDI ports detected";
      midiPortSelect.append(opt);
      midiPortSelect.disabled = true;
      return;
    }
    for (const out of outputs) {
      const opt = document.createElement("option");
      opt.value = out.id;
      opt.textContent = out.manufacturer ? `${out.name} (${out.manufacturer})` : out.name;
      midiPortSelect.append(opt);
    }
    midiPortSelect.disabled = false;
    midiPortSelect.value = midiBridge.selectedOutputId || outputs[0].id;
    midiBridge.selectOutput(midiPortSelect.value);
  }

  midiBridge.onChange = (outputs) => {
    refreshMidiPortSelect(outputs);
    midiStatus.textContent = outputs.length
      ? `Web MIDI active (${outputs.length} port${outputs.length === 1 ? "" : "s"}).`
      : "Web MIDI connected (0 output ports available).";
  };

  if (!midiBridge.isSupported()) {
    connectMidiBtn.disabled = true;
    midiPortSelect.disabled = true;
    midiStatus.textContent =
      "Web MIDI API unavailable in this browser — Web Audio synth & .mid export work everywhere.";
  } else {
    midiStatus.textContent =
      "Web MIDI API available — click Connect Web MIDI to stream live notes to a DAW or hardware synth.";
  }

  connectMidiBtn.addEventListener("click", async () => {
    try {
      const res = await midiBridge.connect();
      refreshMidiPortSelect(res.outputs);
      midiStatus.textContent = res.message;
    } catch (err) {
      midiStatus.textContent = `Web MIDI access declined or unavailable: ${err?.message || err}`;
    }
  });

  midiPortSelect.addEventListener("change", () => {
    midiBridge.selectOutput(midiPortSelect.value);
  });

  function buildExportSnapshot() {
    const voice = getSynthVoiceById(voiceId);
    return captureMelodyExportSnapshot({
      sourceId: currentSource?.id || "melody",
      sourceLabel: currentSource?.label || "Untitled clip",
      sourceKind: currentSource?.kind || "synth",
      durationSec: getCurrentDurationSec(),
      bpm,
      estimatedBpm: estimatedTempo?.bpm ?? null,
      playbackRate,
      quantizeGrid,
      scaleId,
      keyRootPc: getActiveRootPc(),
      loopEnabled,
      loopStartSec,
      loopEndSec,
      voiceId: voice.id,
      voiceLabel: voice.label,
      gmProgram: voice.gmProgram,
      stagesAvailable: {
        basicPitch: Boolean(bpResult),
        crepe: Boolean(crepeResult),
        genre: Boolean(genreResult),
      },
      timingsMs: {
        basicPitch: bpResult?.ms ?? null,
        crepe: crepeResult?.ms ?? null,
        genre: genreResult?.ms ?? null,
      },
      key: detectedKey,
      crepeSummary,
      genreMatch,
      genres: genreResult?.labels || [],
      chords: activeChords,
      notes: activeNotes,
      tabNotes: activeTabNotes,
    });
  }

  dlMidBtn.addEventListener("click", () => {
    if (!activeNotes.length) return;
    const snap = buildExportSnapshot();
    const pkg = encodeStandardMidiFile(snap.notes, {
      bpm: snap.bpm,
      trackName: `WebAI Melody - ${snap.sourceLabel}`,
      gmProgram: snap.gmProgram,
      includePitchBends: usePitchBend,
    });
    const filename = `melody-studio-${snap.sourceId}.mid`;
    triggerBlobDownload(new Blob([pkg.bytes], { type: "audio/midi" }), filename);
    setStatus(
      `Exported ${filename} (${pkg.bytes.length} B · SMF Type 0 · ${pkg.noteCount} notes · ${pkg.pitchBendCount} pitch bends).`,
      "ok",
    );
  });

  dlWavBtn.addEventListener("click", () => {
    if (!activeNotes.length) return;
    const snap = buildExportSnapshot();
    const pcm = renderNotesToPcm(snap.notes, {
      voiceId: snap.voiceId,
      rate: snap.playbackRate,
      sampleRate: BASIC_PITCH_SR,
      loopEnabled: snap.loopEnabled,
      loopStartSec: snap.loopStartSec,
      loopEndSec: snap.loopEndSec,
    });
    const wavBytes = encodeWavPcm16(pcm, BASIC_PITCH_SR);
    const filename = `melody-studio-${snap.sourceId}-${snap.voiceId}.wav`;
    triggerBlobDownload(new Blob([wavBytes], { type: "audio/wav" }), filename);
    setStatus(
      `Bounced ${filename} (${(wavBytes.byteLength / 1024).toFixed(1)} KB · ${snap.voiceLabel} @ ${
        snap.playbackRate.toFixed(2)
      }×).`,
      "ok",
    );
  });

  dlCsvBtn.addEventListener("click", () => {
    if (!activeNotes.length) return;
    const snap = buildExportSnapshot();
    const csv = formatNoteSheetCsv(snap);
    const filename = `melody-studio-${snap.sourceId}-notes.csv`;
    triggerBlobDownload(new Blob([csv], { type: "text/csv;charset=utf-8" }), filename);
    setStatus(`Exported formula-safe ${filename} (${snap.notes.length} notes).`, "ok");
  });

  dlJsonBtn.addEventListener("click", () => {
    if (!currentSource) return;
    const snap = buildExportSnapshot();
    const json = formatNoteSheetJson(snap);
    const filename = `melody-studio-${snap.sourceId}-score.json`;
    triggerBlobDownload(new Blob([json], { type: "application/json;charset=utf-8" }), filename);
    setStatus(`Exported snapshot note sheet ${filename}.`, "ok");
  });

  copyTabBtn.addEventListener("click", async () => {
    try {
      await copyTextToClipboard(asciiTabPre.textContent || "");
      setStatus("Copied 6-string ASCII Guitar TAB to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access unavailable — select and copy the ASCII TAB below.", "err");
    }
  });

  // Resize & Color-Scheme Reactivity
  const ro = new ResizeObserver(() => drawAllCanvases());
  ro.observe(pitchCanvas);
  ro.observe(rollCanvas);
  ro.observe(tabCanvas);

  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => drawAllCanvases());

  // ── 13. Triple Shared Model Loaders (Exact Cache Storage Keys Matching Standalone Routes) ─────

  stageLoaders.bp = createModelLoader({
    mount: $("loader-basic-pitch"),
    group: false,
    label: "Polyphonic MIDI · Basic Pitch",
    model: {
      modelId: BASIC_PITCH_MODEL_ID,
      runtime: BASIC_PITCH_RUNTIME,
      dtype: BASIC_PITCH_DTYPE,
      sizeMB: BASIC_PITCH_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await bpClient.load(onProgress);
      return bpClient;
    },
    dispose: async () => {
      await bpClient.dispose("Basic Pitch released from memory");
    },
    onReady: () => {
      bpReady = true;
      syncControls();
      if (packing) return;
      if (anyBusy()) {
        pendingReadyRerun = true;
      } else if (currentSource && !bpResult && !micLocked()) {
        const mode = pendingRunMode ||
          ((crepeReady && !crepeResult) || (genreReady && !genreResult) ? "auto" : "bp-only");
        pendingRunMode = null;
        void runPipeline({ mode });
      }
    },
    onDispose: () => {
      bpReady = false;
      const wasBusy = isBpBusy();
      bpActiveRunId = 0;
      syncControls();
      // Preserve CREPE & Genre outputs gracefully and NEVER flash .status.err!
      if (!wasBusy && !isCrepeBusy() && !isGenreBusy()) {
        setStatus(
          crepeResult || genreResult
            ? "Basic Pitch released from memory. Pitch contour & genre outputs remain active."
            : "Basic Pitch released from memory. Cached files stay on disk — reload below anytime.",
        );
      }
    },
  });

  stageLoaders.crepe = createModelLoader({
    mount: $("loader-crepe"),
    group: false,
    label: "Pitch Contour · CREPE",
    model: {
      modelId: CREPE_MODEL_ID,
      runtime: CREPE_RUNTIME,
      dtype: CREPE_DTYPE,
      sizeMB: CREPE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await crepeClient.load(onProgress);
      return crepeClient;
    },
    dispose: async () => {
      await crepeClient.dispose("CREPE released from memory");
    },
    onReady: () => {
      crepeReady = true;
      syncControls();
      if (packing) return;
      if (anyBusy()) {
        pendingReadyRerun = true;
      } else if (currentSource && !crepeResult && !micLocked()) {
        const mode = pendingRunMode ||
          ((bpReady && !bpResult) || (genreReady && !genreResult) ? "auto" : "crepe-only");
        pendingRunMode = null;
        void runPipeline({ mode });
      }
    },
    onDispose: () => {
      crepeReady = false;
      const wasBusy = isCrepeBusy();
      crepeActiveRunId = 0;
      syncControls();
      if (!wasBusy && !isBpBusy() && !isGenreBusy()) {
        setStatus(
          bpResult || genreResult
            ? "CREPE released from memory. MIDI notes, Guitar TAB & Synth stay active."
            : "CREPE released from memory. Cached files stay on disk — reload below anytime.",
        );
      }
    },
  });

  stageLoaders.genre = createModelLoader({
    mount: $("loader-genre"),
    group: false,
    label: "Genre Matcher · DistilHuBERT",
    model: {
      modelId: GENRE_MODEL_ID,
      runtime: GENRE_RUNTIME,
      dtype: GENRE_DTYPE,
      sizeMB: GENRE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await genreClient.load(onProgress);
      return genreClient;
    },
    dispose: async () => {
      await genreClient.dispose("DistilHuBERT Music Genre released from memory");
    },
    onReady: () => {
      genreReady = true;
      syncControls();
      if (packing) return;
      if (anyBusy()) {
        pendingReadyRerun = true;
      } else if (currentSource && !genreResult && !micLocked()) {
        const mode = pendingRunMode ||
          ((bpReady && !bpResult) || (crepeReady && !crepeResult) ? "auto" : "genre-only");
        pendingRunMode = null;
        void runPipeline({ mode });
      }
    },
    onDispose: () => {
      genreReady = false;
      const wasBusy = isGenreBusy();
      genreActiveRunId = 0;
      syncControls();
      if (!wasBusy && !isBpBusy() && !isCrepeBusy()) {
        setStatus(
          bpResult || crepeResult
            ? "Genre classifier released from memory. MIDI notes, pitch ribbon & manual synth voices stay active."
            : "Genre classifier released from memory. Cached files stay on disk — reload below anytime.",
        );
      }
    },
  });

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [stageLoaders.bp, stageLoaders.crepe, stageLoaders.genre],
      title: `Local Music Models (~${TOTAL_CORE_SIZE_MB} MB · CPU WASM)`,
      description:
        "Downloads and runs Basic Pitch MIDI transcription (0.3 MB), CREPE pitch tracking (2 MB), and DistilHuBERT genre matching (24 MB) locally.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = packing;
      const isBusy = packSnap.state === "busy";
      packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
        ? Math.round(packSnap.progress.percent)
        : null;
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          if (pipelineProgress) {
            pipelineProgress.hidden = false;
            if (packPercent != null) {
              pipelineProgress.max = 100;
              pipelineProgress.value = packPercent;
            } else {
              pipelineProgress.removeAttribute("value");
            }
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local music models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      packing = isBusy;
      syncControls();
      if (wasPacking && !packing) {
        if (pipelineProgress) {
          pipelineProgress.hidden = true;
          pipelineProgress.value = 0;
        }
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          pendingRunMode = null;
          return;
        }
        const mode = pendingRunMode || "auto";
        pendingRunMode = null;
        if (currentSource && (bpReady || crepeReady || genreReady) && !anyBusy() && !micLocked()) {
          queueMicrotask(() => void runPipeline({ mode }));
        }
      }
    });
  }

  // Clean teardown on pagehide
  window.addEventListener("pagehide", () => {
    runSeq++;
    bpActiveRunId = 0;
    crepeActiveRunId = 0;
    genreActiveRunId = 0;
    micGuard.abort();
    transport.stop();
    ro.disconnect();
    void stopLiveMic({ transcribe: false });
    if (sourceAudioUrl) {
      URL.revokeObjectURL(sourceAudioUrl);
      sourceAudioUrl = null;
    }
    revokeAllDownloadUrls();
    void bpClient.dispose("Page unloading");
    void crepeClient.dispose("Page unloading");
    void genreClient.dispose("Page unloading");
  });

  // Boot default preset immediately
  syncControls();
  await selectPreset(STUDIO_PRESETS[0].id, { autoRun: true });
}
