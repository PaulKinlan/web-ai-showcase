// Read-Along & Karaoke TTS Studio Controller (/showcases/read-along/, standalone PWA: readalong.webai.show)
// Orchestrates two isolated off-main-thread speech workers:
//   Engine 1: ./worker-phonon.js (onnx-community/phonon-31m-en-ONNX, Apache-2.0, Transformers.js 4.3.2)
//   Engine 2: ./worker-kokoro.js (onnx-community/Kokoro-82M-v1.0-ONNX-timestamped, Apache-2.0, kokoro-js 1.2.1)
//
// Zero top-level DOM access so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerReadAlongWebMcpTools cleanly.

import {
  alignKokoroDurationsToWords,
  alignPhononAcousticToWords,
  buildKaraokeVtt,
  buildTimestampsJson,
  clamp,
  COMBINED_WEBGPU_PACK_MB,
  computeWaveformPeaks,
  DEFAULT_SENTENCE_GAP_SEC,
  DEFAULT_SPEED,
  encodeWavPcm16,
  findWordIndexAtTime,
  formatTimecode,
  getPassagePreset,
  getVoiceById,
  KOKORO_TS_DTYPE,
  KOKORO_TS_RUNTIME,
  KOKORO_TS_SIZE_MB,
  KOKORO_VOICES,
  MAX_SPEED,
  MAX_UPLOAD_BYTES,
  MIN_SPEED,
  parseUploadedDocument,
  PASSAGE_PRESETS,
  PHONON_RUNTIME,
  PHONON_WASM_INT8_SIZE_MB,
  PHONON_WEBGPU_SIZE_MB,
  PHONON_VOICES,
  SAMPLE_RATE,
  stitchAudioChunks,
  tokenizeDocument,
} from "./read-along-core.mjs";

export const WORKER_URLS = Object.freeze({
  phonon: new URL("./worker-phonon.js", import.meta.url),
  kokoro: new URL("./worker-kokoro.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Stage Worker Client (with Streaming Chunk Support) ──

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result", "cancelled"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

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
          // Worker already closing
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters.splice(0)) w.reject(err);
    for (const q of this._queue.splice(0)) q.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      for (const w of this._loadWaiters.splice(0)) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") return;

    if (msg.type === "chunk") {
      const entry = msg.id != null ? this._pending.get(msg.id) : this._inFlight;
      if (entry && typeof entry.onChunk === "function") {
        entry.onChunk(msg);
      }
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        for (const w of this._loadWaiters.splice(0)) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
    const next = this._queue.shift();
    if (next.disposeSeq !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} released from memory`));
      this._drainQueue();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.payload, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { type: "ready" });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          for (const w of this._loadWaiters.splice(0)) w.reject(err);
        }
      }
    });
  }

  request(payload, { transfer = [], onChunk = null } = {}) {
    const worker = this._ensureWorker();
    if (!worker) return Promise.reject(new Error(`${this.label} worker unavailable`));
    const id = ++this._id;
    const disposeSeq = this.disposeSeq;
    const message = { ...payload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, disposeSeq, payload: message, transfer, onChunk, resolve, reject });
      this._drainQueue();
    });
  }

  cancelActive() {
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "cancel" });
      } catch {
        // Ignore cancel send errors
      }
    }
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: true });
    return Promise.resolve();
  }

  terminate() {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(`${this.label} terminated`), { sendDispose: false });
  }
}

// ── Feature-Detected WebMCP Tool Registration (agentic-javascript-tools) ────

export function registerReadAlongWebMcpTools(handlers, contextOverride = null) {
  const ctx =
    contextOverride ||
    globalThis.document?.modelContext ||
    globalThis.navigator?.modelContext ||
    null;

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_read_along",
      description:
        "Inspect the active Read-Along Studio passage, selected TTS engine, voice, playback timecode, active karaoke word, and alignment telemetry.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = handlers.getState();
        const activeWord = s.activeWordIdx >= 0 ? s.words[s.activeWordIdx] || null : null;
        return {
          title: s.title,
          presetId: s.presetId,
          engine: s.engine,
          voiceId: s.voiceId,
          speed: s.speed,
          readingRuler: s.readingRuler,
          dyslexiaSpacing: s.dyslexiaSpacing,
          bionicFocus: s.bionicFocus,
          wordCount: s.words.length,
          syncedWordCount: s.words.filter((w) => w.startSec != null).length,
          durationSec: s.durationSec,
          currentTimeSec: Number((s.currentTimeSec || 0).toFixed(3)),
          activeWord: activeWord
            ? { index: activeWord.wordIndex, text: activeWord.text, startSec: activeWord.startSec, endSec: activeWord.endSec }
            : null,
          alignmentMode: s.alignmentMode,
          diagnostics: s.diagnostics,
        };
      },
    },
    {
      name: "set_read_along_passage",
      description:
        "Load a preset or custom passage into Read-Along Studio and optionally adjust playback speed or reading comfort toggles.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", description: "One of: technical-explainer, micro-fiction, legal-terms, bionic-study." },
          text: { type: "string", description: "Optional custom prose passage to load into the reading sheet." },
          speed: { type: "number", description: "Playback speed multiplier between 0.75 and 1.5." },
          readingRuler: { type: "boolean", description: "Enable or disable the line-tracking Reading Ruler." },
          dyslexiaSpacing: { type: "boolean", description: "Enable or disable wide dyslexia-friendly spacing." },
        },
      },
      execute(input = {}) {
        return handlers.applyPassageAndOptions(input);
      },
    },
    {
      name: "export_read_along_vtt",
      description: "Return word-synced WebVTT karaoke captions for the currently synthesized passage.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportVtt();
      },
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore individual registration failure on experimental runtimes
    }
  }

  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── Main Studio Controller ──────────────────────────────────────────────────

export function initReadAlongStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  const dom = doc;
  const $ = (id) => dom.getElementById(id);

  // Initialize shared studio bar & show-code panels
  const shell = typeof initStudioBar === "function" ? initStudioBar({ doc: dom }) : { destroy: () => {} };
  if (typeof hydrateShowCode === "function") hydrateShowCode(dom);

  const workspaceFrame = $("workspaceFrame");
  const presetStrip = $("presetStrip");
  const docFileInput = $("docFileInput");
  const synthesizeBtn = $("synthesizeBtn");
  const sheetKicker = $("sheetKicker");
  const sheetTitle = $("sheetTitle");
  const syncModeBadge = $("syncModeBadge");
  const rulerToggleBtn = $("rulerToggleBtn");
  const dyslexiaToggleBtn = $("dyslexiaToggleBtn");
  const bionicToggleBtn = $("bionicToggleBtn");
  const readingSurfaceWrap = $("readingSurfaceWrap");
  const readingRulerBand = $("readingRulerBand");
  const readingSurface = $("readingSurface");
  const activeWordChip = $("activeWordChip");
  const activeWordMeta = $("activeWordMeta");
  const passageEditor = $("passageEditor");
  const editorCharMeta = $("editorCharMeta");
  const applyEditorBtn = $("applyEditorBtn");

  const waveformCanvas = $("waveformCanvas");
  const waveformFallback = $("waveformFallback");
  const playPauseBtn = $("playPauseBtn");
  const stopBtn = $("stopBtn");
  const prevSentBtn = $("prevSentBtn");
  const nextSentBtn = $("nextSentBtn");
  const timecodeOut = $("timecodeOut");
  const speedRange = $("speedRange");
  const speedOut = $("speedOut");
  const studioAudio = $("studioAudio");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");

  const enginePhononBtn = $("enginePhononBtn");
  const engineKokoroBtn = $("engineKokoroBtn");
  const voiceSelect = $("voiceSelect");
  const voiceDesc = $("voiceDesc");
  const statBackend = $("statBackend");
  const statRtf = $("statRtf");
  const statAlignment = $("statAlignment");
  const statIntegrity = $("statIntegrity");

  const ledgerCountMeta = $("ledgerCountMeta");
  const wordLedgerList = $("wordLedgerList");
  const inspectExportBtn = $("inspectExportBtn");
  const quickWavBtn = $("quickWavBtn");
  const quickVttBtn = $("quickVttBtn");
  const quickJsonBtn = $("quickJsonBtn");

  const diagPhonon = $("diagPhonon");
  const diagKokoro = $("diagKokoro");
  const diagHighlights = $("diagHighlights");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportDialogSub = $("exportDialogSub");
  const exportTabVttBtn = $("exportTabVttBtn");
  const exportTabJsonBtn = $("exportTabJsonBtn");
  const exportPreviewPre = $("exportPreviewPre");
  const dialogCopyVttBtn = $("dialogCopyVttBtn");
  const dialogWavBtn = $("dialogWavBtn");
  const dialogVttBtn = $("dialogVttBtn");
  const dialogJsonBtn = $("dialogJsonBtn");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  const initialPreset = PASSAGE_PRESETS[0];
  const initialParsed = tokenizeDocument(initialPreset.text);

  const state = {
    presetId: initialPreset.id,
    kicker: initialPreset.kicker,
    title: initialPreset.title,
    text: initialParsed.text,
    paragraphs: initialParsed.paragraphs,
    sentences: initialParsed.sentences,
    words: initialParsed.words,

    engine: "phonon", // "phonon" | "kokoro"
    voiceByEngine: {
      phonon: initialPreset.recommendedPhononVoice,
      kokoro: initialPreset.recommendedKokoroVoice,
    },
    get voiceId() {
      return this.voiceByEngine[this.engine];
    },
    speed: DEFAULT_SPEED,
    readingRuler: true,
    dyslexiaSpacing: false,
    bionicFocus: false,

    synthesizing: false,
    runEpoch: 0,
    ready: { phonon: false, kokoro: false },
    hasAudio: false,
    playing: false,
    audioUrl: null,
    pcm: new Float32Array(0),
    waveformPeaks: new Float32Array(0),
    durationSec: 0,
    currentTimeSec: 0,
    activeWordIdx: -1,
    activeSentenceIdx: -1,
    alignmentMode: "",
    exportTab: "vtt",

    diagnostics: {
      backend: "Awaiting load",
      dtype: "—",
      phononBackend: "Not loaded",
      kokoroBackend: "Not loaded",
      synthMs: null,
      rtf: null,
      nanCount: 0,
      samplesPerFrame: null,
      highlightApiSupported: typeof CSS !== "undefined" && Boolean(CSS.highlights) && typeof globalThis.Highlight === "function",
    },
  };

  // Cached TreeWalker text nodes & Range maps rebuilt ONLY when passage text changes
  let paragraphTextNodes = [];
  let wordRanges = [];
  let sentenceRanges = [];
  let bionicRanges = [];
  let lastPaintedWordIdx = -2;
  let lastPaintedSentenceIdx = -2;
  let rafId = 0;

  const phononClient = new StageWorkerClient({
    label: "Phonon-31M",
    workerUrl: WORKER_URLS.phonon,
  });
  const kokoroClient = new StageWorkerClient({
    label: "Kokoro-82M Timestamped",
    workerUrl: WORKER_URLS.kokoro,
  });

  let phononLoader = null;
  let kokoroLoader = null;
  let studioPack = null;

  // ── Status, Progress & Blob Downloads ──────────────────────────────────────

  function setStatus(message, tone = "") {
    studioStatus.textContent = message;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok") studioStatus.classList.add("ok");
    if (tone === "err") studioStatus.classList.add("err");
  }

  function setProgress(pct, visible = true) {
    if (!visible) {
      pipelineProgress.hidden = true;
      pipelineProgress.value = 0;
      return;
    }
    pipelineProgress.hidden = false;
    pipelineProgress.value = clamp(Math.round(pct), 0, 100);
  }

  function revokeAudioUrl() {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
      state.audioUrl = null;
    }
  }

  function triggerBlobDownload(data, filename, mimeType) {
    const blob = data instanceof Blob ? data : new Blob([data], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = dom.createElement("a");
    a.href = url;
    a.download = filename;
    dom.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  // ── CSS Custom Highlight API Engine (TreeWalker + Range, Zero DOM Mutation) ─

  function clearCustomHighlights() {
    if (!state.diagnostics.highlightApiSupported) return;
    CSS.highlights.delete("read-along-sentence");
    CSS.highlights.delete("read-along-spoken");
    CSS.highlights.delete("read-along-active");
    CSS.highlights.delete("read-along-bionic");
  }

  function rebuildTextNodeRanges() {
    paragraphTextNodes = [];
    wordRanges = [];
    sentenceRanges = [];
    bionicRanges = [];

    // Collect plain Text nodes strictly via TreeWalker (modern-web-guidance: highlight-text-ranges)
    const pEls = readingSurface.querySelectorAll("p[data-para-idx]");
    for (const pEl of pEls) {
      const pIdx = Number(pEl.dataset.paraIdx);
      const walker = dom.createTreeWalker(pEl, NodeFilter.SHOW_TEXT);
      const textNode = walker.nextNode();
      paragraphTextNodes[pIdx] = textNode || null;
    }

    for (const s of state.sentences) {
      const node = paragraphTextNodes[s.paragraphIndex];
      if (!node || !node.textContent) {
        sentenceRanges.push(null);
        continue;
      }
      const len = node.textContent.length;
      const r = dom.createRange();
      r.setStart(node, clamp(s.charStart, 0, len));
      r.setEnd(node, clamp(s.charEnd, 0, len));
      sentenceRanges.push(r);
    }

    for (const w of state.words) {
      const node = paragraphTextNodes[w.paragraphIndex];
      if (!node || !node.textContent) {
        wordRanges.push(null);
        bionicRanges.push(null);
        continue;
      }
      const len = node.textContent.length;
      const wr = dom.createRange();
      wr.setStart(node, clamp(w.charStart, 0, len));
      wr.setEnd(node, clamp(w.charEnd, 0, len));
      wordRanges.push(wr);

      const br = dom.createRange();
      br.setStart(node, clamp(w.bionicStart, 0, len));
      br.setEnd(node, clamp(w.bionicEnd, 0, len));
      bionicRanges.push(br);
    }

    lastPaintedWordIdx = -2;
    lastPaintedSentenceIdx = -2;
    paintBionicHighlight();
  }

  function paintBionicHighlight() {
    if (!state.diagnostics.highlightApiSupported) return;
    CSS.highlights.delete("read-along-bionic");
    if (!state.bionicFocus) return;
    const valid = bionicRanges.filter(Boolean);
    if (valid.length === 0) return;
    const hl = new globalThis.Highlight(...valid);
    hl.priority = 2;
    CSS.highlights.set("read-along-bionic", hl);
  }

  function updateReadingRulerPosition(wordIdx) {
    if (!state.readingRuler) {
      readingRulerBand.hidden = true;
      return;
    }
    const targetIdx = wordIdx >= 0 ? wordIdx : 0;
    const r = wordRanges[targetIdx];
    if (!r) {
      readingRulerBand.hidden = true;
      return;
    }
    const wrapRect = readingSurfaceWrap.getBoundingClientRect();
    const wordRect = r.getBoundingClientRect();
    if (!wrapRect.height || !wordRect.height) {
      readingRulerBand.hidden = true;
      return;
    }
    const padY = 5;
    const topPx = Math.max(4, wordRect.top - wrapRect.top - padY);
    const heightPx = Math.max(28, wordRect.height + padY * 2);
    readingRulerBand.hidden = false;
    readingRulerBand.style.transform = `translateY(${Math.round(topPx)}px)`;
    readingRulerBand.style.blockSize = `${Math.round(heightPx)}px`;
  }

  function paintKaraokeHighlights(wordIdx, force = false) {
    const word = wordIdx >= 0 ? state.words[wordIdx] || null : null;
    const sentenceIdx = word ? word.sentenceIndex : -1;

    if (!force && wordIdx === lastPaintedWordIdx && sentenceIdx === lastPaintedSentenceIdx) {
      return;
    }
    lastPaintedWordIdx = wordIdx;
    lastPaintedSentenceIdx = sentenceIdx;
    state.activeWordIdx = wordIdx;
    state.activeSentenceIdx = sentenceIdx;

    if (state.diagnostics.highlightApiSupported) {
      CSS.highlights.delete("read-along-sentence");
      CSS.highlights.delete("read-along-spoken");
      CSS.highlights.delete("read-along-active");

      if (sentenceIdx >= 0 && sentenceRanges[sentenceIdx]) {
        const sHl = new globalThis.Highlight(sentenceRanges[sentenceIdx]);
        sHl.priority = 0;
        CSS.highlights.set("read-along-sentence", sHl);
      }

      if (wordIdx > 0) {
        const spoken = [];
        for (let i = 0; i < wordIdx; i++) {
          if (wordRanges[i]) spoken.push(wordRanges[i]);
        }
        if (spoken.length > 0) {
          const spHl = new globalThis.Highlight(...spoken);
          spHl.priority = 1;
          CSS.highlights.set("read-along-spoken", spHl);
        }
      }

      if (wordIdx >= 0 && wordRanges[wordIdx]) {
        const actHl = new globalThis.Highlight(wordRanges[wordIdx]);
        actHl.priority = 3;
        CSS.highlights.set("read-along-active", actHl);
      }
    }

    updateReadingRulerPosition(wordIdx);

    if (word) {
      activeWordChip.textContent = word.text;
      const timing =
        word.startSec != null && word.endSec != null
          ? `${word.startSec.toFixed(2)}s – ${word.endSec.toFixed(2)}s`
          : "awaiting synthesis";
      const ipaPart = word.ipa ? ` · /${word.ipa}/` : "";
      activeWordMeta.textContent = `Word ${word.wordIndex + 1}/${state.words.length} · ${timing}${ipaPart}`;
    } else {
      activeWordChip.textContent = "—";
      activeWordMeta.textContent = `${state.words.length} words · ${state.sentences.length} sentences`;
    }

    // Highlight active row in Word Timestamp Ledger without full DOM rebuild
    const prevCurrent = wordLedgerList.querySelector('[aria-current="true"]');
    if (prevCurrent) prevCurrent.removeAttribute("aria-current");
    if (wordIdx >= 0) {
      const nextBtn = wordLedgerList.querySelector(`button[data-ledger-word="${wordIdx}"]`);
      if (nextBtn) {
        nextBtn.setAttribute("aria-current", "true");
        nextBtn.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }
  }

  /**
   * Resolve a pointer click anywhere inside #readingSurface to the exact clicked word index
   * using precomputed Range client rects (works across all browsers and synthetic clicks).
   */
  function findWordIndexAtPoint(clientX, clientY) {
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < wordRanges.length; i++) {
      const r = wordRanges[i];
      if (!r) continue;
      const rects = r.getClientRects();
      for (let j = 0; j < rects.length; j++) {
        const rc = rects[j];
        if (clientX >= rc.left - 3 && clientX <= rc.right + 3 && clientY >= rc.top - 4 && clientY <= rc.bottom + 4) {
          return i;
        }
        const dx = clientX < rc.left ? rc.left - clientX : clientX > rc.right ? clientX - rc.right : 0;
        const dy = clientY < rc.top ? rc.top - clientY : clientY > rc.bottom ? clientY - rc.bottom : 0;
        const dist = Math.hypot(dx, dy * 2.2);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
    }
    return bestDist <= 28 ? bestIdx : -1;
  }

  // ── Waveform Scrubber Canvas (Theme-Reactive Semantic Tokens) ──────────────

  function drawWaveformCanvas() {
    const ctx = waveformCanvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.max(1, Math.min(2, globalThis.devicePixelRatio || 1));
    const cssW = Math.max(240, Math.round(waveformCanvas.clientWidth || 640));
    const cssH = Math.max(64, Math.round(waveformCanvas.clientHeight || 86));
    if (waveformCanvas.width !== cssW * dpr || waveformCanvas.height !== cssH * dpr) {
      waveformCanvas.width = cssW * dpr;
      waveformCanvas.height = cssH * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);

    const cs = globalThis.getComputedStyle(dom.documentElement);
    const bg = cs.getPropertyValue("--background").trim() || "rgb(249 248 244)";
    const border = cs.getPropertyValue("--border").trim() || "rgb(226 221 211)";
    const muted = cs.getPropertyValue("--muted").trim() || "rgb(87 83 78)";
    const accent = cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)";
    const good = cs.getPropertyValue("--good").trim() || "rgb(21 108 50)";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // Center horizon line
    const midY = cssH * 0.5;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(cssW, midY);
    ctx.stroke();

    const dur = state.durationSec;
    const progressFrac = dur > 0 ? clamp(state.currentTimeSec / dur, 0, 1) : 0;

    if (!state.waveformPeaks || state.waveformPeaks.length === 0 || dur <= 0) {
      ctx.fillStyle = muted;
      ctx.font = '500 12px "SF Mono", ui-monospace, Menlo, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Synthesize passage above to inspect 24 kHz waveform & word markers", cssW / 2, midY);
      ctx.restore();
      return;
    }

    // Sentence boundary dividers
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    for (let i = 1; i < state.sentences.length; i++) {
      const s = state.sentences[i];
      if (s.startSec == null) continue;
      const sx = (s.startSec / dur) * cssW;
      ctx.beginPath();
      ctx.moveTo(sx, 6);
      ctx.lineTo(sx, cssH - 6);
      ctx.stroke();
    }

    // Waveform amplitude bars colored by spoken vs upcoming
    const n = state.waveformPeaks.length;
    const step = cssW / n;
    const barW = Math.max(1.5, step * 0.65);
    const maxAmp = cssH * 0.4;
    const playX = progressFrac * cssW;

    for (let i = 0; i < n; i++) {
      const x = i * step + (step - barW) * 0.5;
      const h = Math.max(3, state.waveformPeaks[i] * maxAmp * 2);
      ctx.fillStyle = x <= playX ? good : muted;
      ctx.globalAlpha = x <= playX ? 0.85 : 0.42;
      ctx.fillRect(x, midY - h * 0.5, barW, h);
    }
    ctx.globalAlpha = 1;

    // Active word band highlight on waveform
    const activeW = state.activeWordIdx >= 0 ? state.words[state.activeWordIdx] : null;
    if (activeW && activeW.startSec != null && activeW.endSec != null) {
      const wx0 = (activeW.startSec / dur) * cssW;
      const wx1 = Math.max(wx0 + 3, (activeW.endSec / dur) * cssW);
      ctx.fillStyle = accent;
      ctx.globalAlpha = 0.22;
      ctx.fillRect(wx0, 0, wx1 - wx0, cssH);
      ctx.globalAlpha = 1;
    }

    // Crisp vertical playhead
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, cssH);
    ctx.stroke();

    ctx.restore();

    // Keep accessible canvas ARIA & fallback synchronized
    waveformCanvas.setAttribute("aria-valuemax", String(Number(dur.toFixed(1))));
    waveformCanvas.setAttribute("aria-valuenow", String(Number(state.currentTimeSec.toFixed(1))));
    waveformCanvas.setAttribute(
      "aria-valuetext",
      `${formatTimecode(state.currentTimeSec)} of ${formatTimecode(dur)}${activeW ? ` — ${activeW.text}` : ""}`,
    );
    waveformFallback.textContent = `24 kHz synthesized waveform (${dur.toFixed(2)} seconds, ${state.words.filter((w) => w.startSec != null).length} synced words). Playhead at ${formatTimecode(state.currentTimeSec)}.`;
  }

  // ── Renderers (Safe DOM Construction Only) ─────────────────────────────────

  function renderPresetButtons() {
    presetStrip.replaceChildren();
    for (const p of PASSAGE_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ra-preset-btn";
      btn.dataset.presetId = p.id;
      btn.setAttribute("aria-pressed", state.presetId === p.id ? "true" : "false");

      const title = dom.createElement("strong");
      title.textContent = p.label;
      const sub = dom.createElement("span");
      sub.textContent = p.subtitle;

      btn.append(title, sub);
      btn.addEventListener("click", () => {
        loadPassage({
          presetId: p.id,
          kicker: p.kicker,
          title: p.title,
          text: p.text,
          recommendedPhononVoice: p.recommendedPhononVoice,
          recommendedKokoroVoice: p.recommendedKokoroVoice,
          recommendedRuler: p.recommendedRuler,
          recommendedDyslexia: p.recommendedDyslexia,
          recommendedBionic: p.recommendedBionic,
        });
      });
      presetStrip.append(btn);
    }
  }

  function renderVoiceOptions() {
    const voices = state.engine === "kokoro" ? KOKORO_VOICES : PHONON_VOICES;
    voiceSelect.replaceChildren();
    const groups = new Map();
    for (const v of voices) {
      if (!groups.has(v.accent)) groups.set(v.accent, []);
      groups.get(v.accent).push(v);
    }
    for (const [accent, list] of groups.entries()) {
      const og = dom.createElement("optgroup");
      og.label = accent;
      for (const v of list) {
        const opt = dom.createElement("option");
        opt.value = v.id;
        opt.textContent = `${v.name} · ${v.gender}${v.grade ? ` (${v.grade})` : ""}`;
        og.append(opt);
      }
      voiceSelect.append(og);
    }
    const activeVoice = getVoiceById(state.engine, state.voiceId);
    state.voiceByEngine[state.engine] = activeVoice.id;
    voiceSelect.value = activeVoice.id;
    voiceDesc.textContent = activeVoice.description;
  }

  function renderReadingSurface() {
    clearCustomHighlights();
    readingSurface.replaceChildren();
    sheetKicker.textContent = state.kicker;
    sheetTitle.textContent = state.title;

    for (const p of state.paragraphs) {
      const pEl = dom.createElement("p");
      pEl.dataset.paraIdx = String(p.paragraphIndex);
      pEl.textContent = p.text;
      readingSurface.append(pEl);
    }

    readingSurface.dataset.dyslexia = state.dyslexiaSpacing ? "true" : "false";
    readingSurfaceWrap.dataset.dyslexia = state.dyslexiaSpacing ? "true" : "false";

    rebuildTextNodeRanges();
    paintKaraokeHighlights(state.hasAudio ? Math.max(0, state.activeWordIdx) : -1, true);
    if (state.readingRuler && state.words.length > 0) {
      updateReadingRulerPosition(Math.max(0, state.activeWordIdx));
    }
  }

  function renderWordLedger() {
    wordLedgerList.replaceChildren();
    const synced = state.words.filter((w) => w.startSec != null && w.endSec != null);
    ledgerCountMeta.textContent = `${synced.length}/${state.words.length} synced`;

    if (synced.length === 0) {
      const li = dom.createElement("li");
      li.className = "ra-ledger-empty";
      li.textContent =
        "Synthesize this passage to populate clickable word-level timestamps and WebVTT karaoke cues.";
      wordLedgerList.append(li);
      return;
    }

    const frag = dom.createDocumentFragment();
    for (const w of synced) {
      const li = dom.createElement("li");
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ra-word-row-btn";
      btn.dataset.ledgerWord = String(w.wordIndex);
      if (w.wordIndex === state.activeWordIdx) btn.setAttribute("aria-current", "true");

      const idxEl = dom.createElement("span");
      idxEl.className = "ra-word-idx";
      idxEl.textContent = `#${w.wordIndex + 1}`;

      const txtEl = dom.createElement("span");
      txtEl.className = "ra-word-text";
      txtEl.textContent = w.ipa ? `${w.text}  /${w.ipa}/` : w.text;

      const timeEl = dom.createElement("span");
      timeEl.className = "ra-word-time";
      timeEl.textContent = `${w.startSec.toFixed(2)}s – ${w.endSec.toFixed(2)}s`;

      btn.append(idxEl, txtEl, timeEl);
      btn.addEventListener("click", () => seekToWordIndex(w.wordIndex, { autoPlay: true }));
      li.append(btn);
      frag.append(li);
    }
    wordLedgerList.append(frag);
  }

  function renderTelemetryAndControls() {
    // Top preset pressed states
    for (const btn of presetStrip.querySelectorAll("[data-preset-id]")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === state.presetId ? "true" : "false");
    }

    // Engine switch states
    enginePhononBtn.setAttribute("aria-pressed", state.engine === "phonon" ? "true" : "false");
    engineKokoroBtn.setAttribute("aria-pressed", state.engine === "kokoro" ? "true" : "false");

    // Comfort toggle states
    rulerToggleBtn.setAttribute("aria-pressed", state.readingRuler ? "true" : "false");
    dyslexiaToggleBtn.setAttribute("aria-pressed", state.dyslexiaSpacing ? "true" : "false");
    bionicToggleBtn.setAttribute("aria-pressed", state.bionicFocus ? "true" : "false");

    // Primary synthesis CTA label reflects active engine & cache readiness
    const activeReady = state.engine === "kokoro" ? state.ready.kokoro : state.ready.phonon;
    if (state.synthesizing) {
      synthesizeBtn.textContent = "Synthesizing…";
      synthesizeBtn.disabled = true;
    } else if (activeReady) {
      synthesizeBtn.textContent =
        state.engine === "kokoro" ? "Synthesize (Kokoro Timestamps)" : "Synthesize & Read Aloud";
      synthesizeBtn.disabled = false;
    } else {
      synthesizeBtn.textContent =
        state.engine === "kokoro"
          ? `Download & Sync Kokoro (~${KOKORO_TS_SIZE_MB} MB)`
          : `Download & Read Aloud (~${PHONON_WEBGPU_SIZE_MB} MB)`;
      synthesizeBtn.disabled = false;
    }

    // Playback & export controls stay honestly disabled until real synthesized audio exists
    const canPlay = state.hasAudio && state.durationSec > 0;
    playPauseBtn.disabled = !canPlay;
    playPauseBtn.textContent = state.playing ? "Pause" : "Play";
    playPauseBtn.setAttribute("aria-pressed", state.playing ? "true" : "false");
    stopBtn.disabled = !canPlay;
    prevSentBtn.disabled = !canPlay;
    nextSentBtn.disabled = !canPlay;
    inspectExportBtn.disabled = !canPlay;
    quickWavBtn.disabled = !canPlay;
    quickVttBtn.disabled = !canPlay;
    quickJsonBtn.disabled = !canPlay;

    speedRange.value = String(state.speed);
    speedOut.textContent = `${state.speed.toFixed(2)}×`;
    timecodeOut.textContent = `${formatTimecode(state.currentTimeSec)} / ${formatTimecode(state.durationSec)}`;

    // Alignment badge
    if (state.alignmentMode === "neural-phoneme-durations") {
      syncModeBadge.textContent = "Synced · Kokoro Neural Durations";
      syncModeBadge.classList.add("is-good");
    } else if (state.alignmentMode === "chunk-acoustic-syllable") {
      syncModeBadge.textContent = "Synced · Phonon Acoustic Envelope";
      syncModeBadge.classList.add("is-good");
    } else {
      syncModeBadge.textContent = `${state.words.length} words ready`;
      syncModeBadge.classList.remove("is-good");
    }

    // Telemetry cells
    statBackend.textContent =
      state.diagnostics.dtype !== "—"
        ? `${state.diagnostics.backend} (${state.diagnostics.dtype})`
        : state.diagnostics.backend;
    statRtf.textContent =
      state.diagnostics.rtf != null && state.diagnostics.synthMs != null
        ? `${state.diagnostics.rtf.toFixed(2)}× RTF (${state.diagnostics.synthMs} ms)`
        : "Not run";
    statAlignment.textContent =
      state.alignmentMode === "neural-phoneme-durations"
        ? `Neural durations (${state.diagnostics.samplesPerFrame || 600} smp/f)`
        : state.alignmentMode === "chunk-acoustic-syllable"
          ? "10 ms RMS + syllable"
          : "Awaiting audio";
    statIntegrity.textContent = state.hasAudio
      ? `${state.diagnostics.nanCount} NaN · 24 kHz PCM`
      : "0 NaN · idle";

    diagPhonon.textContent = state.diagnostics.phononBackend;
    diagKokoro.textContent = state.diagnostics.kokoroBackend;
    diagHighlights.textContent = state.diagnostics.highlightApiSupported
      ? "CSS.highlights (3 layers)"
      : "Progressive fallback";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${state.words.filter((w) => w.startSec != null).length} words`;

    drawWaveformCanvas();
  }

  // ── Playback Clock & Click-to-Seek Synchronizer ────────────────────────────

  function stopPlaybackLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function syncFromAudioClock() {
    const t = Number.isFinite(studioAudio.currentTime) ? studioAudio.currentTime : 0;
    state.currentTimeSec = clamp(t, 0, Math.max(0, state.durationSec));
    const idx = findWordIndexAtTime(state.words, state.currentTimeSec);
    paintKaraokeHighlights(idx);
    timecodeOut.textContent = `${formatTimecode(state.currentTimeSec)} / ${formatTimecode(state.durationSec)}`;
    drawWaveformCanvas();
  }

  function startPlaybackLoop() {
    stopPlaybackLoop();
    const tick = () => {
      syncFromAudioClock();
      if (state.playing && !studioAudio.paused && !studioAudio.ended) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    };
    rafId = requestAnimationFrame(tick);
  }

  function seekToTime(targetSec, { autoPlay = false } = {}) {
    if (!state.hasAudio || state.durationSec <= 0) return;
    const clamped = clamp(targetSec, 0, Math.max(0, state.durationSec - 0.01));
    state.currentTimeSec = clamped;
    try {
      studioAudio.currentTime = clamped;
    } catch {
      // Ignore if media not yet seekable
    }
    const idx = findWordIndexAtTime(state.words, clamped);
    paintKaraokeHighlights(idx, true);
    renderTelemetryAndControls();
    if (autoPlay && studioAudio.paused) {
      studioAudio.playbackRate = state.speed;
      studioAudio.play().catch(() => {});
    }
  }

  function seekToWordIndex(wordIdx, { autoPlay = false } = {}) {
    if (wordIdx < 0 || wordIdx >= state.words.length) return;
    const w = state.words[wordIdx];
    if (state.hasAudio && w.startSec != null) {
      seekToTime(w.startSec, { autoPlay });
      setStatus(`Seeked to word #${w.wordIndex + 1} "${w.text}" (${w.startSec.toFixed(2)}s).`, "ok");
    } else {
      paintKaraokeHighlights(wordIdx, true);
      setStatus(`Focused word #${w.wordIndex + 1} "${w.text}". Synthesize audio to hear playback from here.`);
    }
  }

  function stepSentence(delta) {
    if (!state.hasAudio || state.sentences.length === 0) return;
    const curSent = Math.max(0, state.activeSentenceIdx);
    const nextSent = clamp(curSent + delta, 0, state.sentences.length - 1);
    const s = state.sentences[nextSent];
    if (s && s.startSec != null) {
      seekToTime(s.startSec, { autoPlay: state.playing });
    }
  }

  // ── Passage Loading & File Handling ────────────────────────────────────────

  function resetAudioState() {
    stopPlaybackLoop();
    try {
      studioAudio.pause();
      studioAudio.removeAttribute("src");
      studioAudio.load();
    } catch {
      // Ignore audio reset errors
    }
    revokeAudioUrl();
    state.playing = false;
    state.hasAudio = false;
    state.pcm = new Float32Array(0);
    state.waveformPeaks = new Float32Array(0);
    state.durationSec = 0;
    state.currentTimeSec = 0;
    state.activeWordIdx = -1;
    state.activeSentenceIdx = -1;
    state.alignmentMode = "";
  }

  function loadPassage({
    presetId = "custom",
    kicker = "CUSTOM PASSAGE · LOCAL",
    title = "Custom Passage",
    text = "",
    recommendedPhononVoice = null,
    recommendedKokoroVoice = null,
    recommendedRuler = null,
    recommendedDyslexia = null,
    recommendedBionic = null,
  }) {
    if (state.synthesizing) {
      state.runEpoch += 1;
      phononClient.cancelActive();
      kokoroClient.cancelActive();
      state.synthesizing = false;
      setProgress(0, false);
    }
    resetAudioState();

    const parsed = tokenizeDocument(text);
    state.presetId = presetId;
    state.kicker = kicker;
    state.title = title;
    state.text = parsed.text;
    state.paragraphs = parsed.paragraphs;
    state.sentences = parsed.sentences;
    state.words = parsed.words;

    if (recommendedPhononVoice) state.voiceByEngine.phonon = recommendedPhononVoice;
    if (recommendedKokoroVoice) state.voiceByEngine.kokoro = recommendedKokoroVoice;
    if (typeof recommendedRuler === "boolean") state.readingRuler = recommendedRuler;
    if (typeof recommendedDyslexia === "boolean") state.dyslexiaSpacing = recommendedDyslexia;
    if (typeof recommendedBionic === "boolean") state.bionicFocus = recommendedBionic;

    passageEditor.value = state.text;
    editorCharMeta.textContent = `${state.text.length} chars · ${state.words.length} words`;

    renderVoiceOptions();
    renderReadingSurface();
    renderWordLedger();
    renderTelemetryAndControls();
    setStatus(
      `Loaded "${state.title}" (${state.words.length} words, ${state.sentences.length} sentences). Click ${synthesizeBtn.textContent} to synthesize locally.`,
    );
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File "${file.name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1024)} KB local passage limit.`, "err");
      return;
    }
    try {
      const raw = await file.text();
      const cleaned = parseUploadedDocument(raw, file.name);
      if (!cleaned) {
        setStatus(`No readable text found in "${file.name}".`, "err");
        return;
      }
      loadPassage({
        presetId: "custom",
        kicker: "IMPORTED DOCUMENT · LOCAL",
        title: file.name.replace(/\.[^.]+$/, "") || "Imported Document",
        text: cleaned,
      });
      setStatus(`Imported "${file.name}" (${state.words.length} words) 100% locally.`, "ok");
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── Real Off-Main-Thread Neural Synthesis Pipeline ─────────────────────────

  async function ensureEngineLoaded(engine) {
    const loader = engine === "kokoro" ? kokoroLoader : phononLoader;
    const client = engine === "kokoro" ? kokoroClient : phononClient;
    if (state.ready[engine]) return true;

    setStatus(
      engine === "kokoro"
        ? `Downloading & initializing Kokoro-82M Timestamped (~${KOKORO_TS_SIZE_MB} MB CPU WASM q8)…`
        : `Downloading & initializing Phonon-31M Streaming TTS (~${PHONON_WEBGPU_SIZE_MB} MB WebGPU / ~${PHONON_WASM_INT8_SIZE_MB} MB CPU WASM)…`,
    );

    if (loader && typeof loader.triggerPrimaryAction === "function") {
      // First call waits for any initial cache check or runs download; second call triggers download if first was checking.
      await loader.triggerPrimaryAction();
      if (!state.ready[engine]) {
        const snap = loader.getSnapshot?.();
        if (snap && (snap.actionKind === "download" || snap.actionKind === "redownload" || snap.actionKind === "load" || snap.actionKind === "retry")) {
          await loader.triggerPrimaryAction();
        }
      }
    } else {
      await client.load();
    }
    return state.ready[engine];
  }

  async function runSynthesis() {
    if (state.synthesizing) return;
    if (state.sentences.length === 0) {
      setStatus("Enter or paste a passage before synthesizing audio.", "err");
      return;
    }

    const engine = state.engine;
    const voice = getVoiceById(engine, state.voiceId);
    const epoch = ++state.runEpoch;

    state.synthesizing = true;
    resetAudioState();
    for (const w of state.words) {
      w.startSec = null;
      w.endSec = null;
      w.ipa = "";
      w.alignmentSource = null;
    }
    for (const s of state.sentences) {
      s.startSec = null;
      s.endSec = null;
    }
    renderTelemetryAndControls();
    setProgress(4, true);

    try {
      const ok = await ensureEngineLoaded(engine);
      if (!ok || epoch !== state.runEpoch) {
        state.synthesizing = false;
        setProgress(0, false);
        renderTelemetryAndControls();
        return;
      }

      const client = engine === "kokoro" ? kokoroClient : phononClient;
      const chunksBySentence = new Array(state.sentences.length).fill(null);
      let completedChunks = 0;
      let runningOffsetSec = 0;
      let totalNan = 0;
      let lastSamplesPerFrame = null;

      setStatus(
        `Synthesizing ${state.sentences.length} sentences with ${engine === "kokoro" ? "Kokoro-82M Timestamped" : "Phonon-31M"} (${voice.name})…`,
      );

      const sentencePayload = state.sentences.map((s) => ({
        sentenceIndex: s.sentenceIndex,
        text: s.text,
      }));

      const finalMsg = await client.request(
        {
          type: "synthesize",
          sentences: sentencePayload,
          voiceId: voice.id,
          speed: state.speed,
          temperature: 0.3,
        },
        {
          onChunk: (chunk) => {
            if (epoch !== state.runEpoch) return;
            const sIdx = chunk.sentenceIndex;
            const sent = state.sentences[sIdx];
            if (!sent) return;

            chunksBySentence[sIdx] = { pcm: chunk.pcm, rate: chunk.rate || SAMPLE_RATE };
            completedChunks += 1;
            totalNan += chunk.nan || 0;
            if (chunk.samplesPerFrame) lastSamplesPerFrame = chunk.samplesPerFrame;

            const chunkStartSec = Number(runningOffsetSec.toFixed(3));
            const chunkDurSec = chunk.pcm.length / (chunk.rate || SAMPLE_RATE);
            sent.startSec = chunkStartSec;
            sent.endSec = Number((chunkStartSec + chunkDurSec).toFixed(3));

            const sentWords = state.words.slice(sent.wordStart, sent.wordEnd);
            const aligned =
              engine === "kokoro" && Array.isArray(chunk.durations) && chunk.durations.length > 0
                ? alignKokoroDurationsToWords(sentWords, {
                    inputIds: chunk.inputIds,
                    durations: chunk.durations,
                    tokenLabels: chunk.tokenLabels,
                    chunkStartSec,
                    chunkDurSec,
                  })
                : alignPhononAcousticToWords(sentWords, chunk.pcm, chunk.rate || SAMPLE_RATE, chunkStartSec);

            for (let k = 0; k < aligned.length; k++) {
              const target = state.words[sent.wordStart + k];
              if (target) {
                target.startSec = aligned[k].startSec;
                target.endSec = aligned[k].endSec;
                target.ipa = aligned[k].ipa || "";
                target.alignmentSource = aligned[k].alignmentSource;
              }
            }

            runningOffsetSec += chunkDurSec + DEFAULT_SENTENCE_GAP_SEC;
            const pct = Math.round((completedChunks / Math.max(1, state.sentences.length)) * 96);
            setProgress(pct, true);
            setStatus(
              `Streamed sentence ${completedChunks}/${state.sentences.length} (${chunk.durSec.toFixed(2)}s audio in ${chunk.genMs} ms · ${chunk.device} ${chunk.dtype})…`,
            );
          },
        },
      );

      if (epoch !== state.runEpoch || finalMsg?.type === "cancelled") {
        state.synthesizing = false;
        setProgress(0, false);
        renderTelemetryAndControls();
        return;
      }

      await yieldToMain();

      // Stitch all streamed 24 kHz chunks with clean sentence gaps
      const stitched = stitchAudioChunks(chunksBySentence, SAMPLE_RATE, DEFAULT_SENTENCE_GAP_SEC);
      if (!stitched.pcm.length) {
        throw new Error("TTS worker finished without returning audio samples.");
      }

      const wavBuf = encodeWavPcm16(stitched.pcm, SAMPLE_RATE);
      revokeAudioUrl();
      state.audioUrl = URL.createObjectURL(new Blob([wavBuf], { type: "audio/wav" }));
      state.pcm = stitched.pcm;
      state.waveformPeaks = computeWaveformPeaks(stitched.pcm, 132);
      state.durationSec = stitched.durationSec;
      state.currentTimeSec = 0;
      state.hasAudio = true;
      state.alignmentMode =
        engine === "kokoro" ? "neural-phoneme-durations" : "chunk-acoustic-syllable";

      state.diagnostics.backend = finalMsg.device === "webgpu" ? "WebGPU" : "CPU WASM";
      state.diagnostics.dtype = finalMsg.dtype || (engine === "kokoro" ? KOKORO_TS_DTYPE : "q4f16");
      state.diagnostics.synthMs = finalMsg.totalGenMs;
      state.diagnostics.rtf = finalMsg.rtf;
      state.diagnostics.nanCount = totalNan;
      state.diagnostics.samplesPerFrame = lastSamplesPerFrame;

      studioAudio.src = state.audioUrl;
      studioAudio.playbackRate = state.speed;
      if ("preservesPitch" in studioAudio) studioAudio.preservesPitch = true;

      state.synthesizing = false;
      setProgress(100, false);
      renderWordLedger();
      paintKaraokeHighlights(0, true);
      renderTelemetryAndControls();

      setStatus(
        `Ready — synthesized ${stitched.durationSec.toFixed(2)}s 24 kHz audio in ${finalMsg.totalGenMs} ms (${finalMsg.rtf}× RTF, ${totalNan} NaN) via ${engine === "kokoro" ? "Kokoro-82M native phoneme durations" : `Phonon-31M ${finalMsg.device} ${finalMsg.dtype}`}. Click Play or click any word to seek.`,
        "ok",
      );
    } catch (err) {
      state.synthesizing = false;
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`Synthesis error: ${String(err?.message || err)}`, "err");
      }
      renderTelemetryAndControls();
    }
  }

  // ── Export Dialog & Downloads (.wav, .vtt, .json) ──────────────────────────

  function getCurrentVtt() {
    return buildKaraokeVtt(state.words, state.sentences);
  }

  function getCurrentJson() {
    return buildTimestampsJson({
      title: state.title,
      presetId: state.presetId,
      engine: state.engine,
      voice: getVoiceById(state.engine, state.voiceId),
      speed: state.speed,
      sampleRate: SAMPLE_RATE,
      durationSec: state.durationSec,
      alignmentMode: state.alignmentMode,
      words: state.words,
      sentences: state.sentences,
      diagnostics: state.diagnostics,
    });
  }

  function renderExportDialogPreview() {
    exportTabVttBtn.setAttribute("aria-pressed", state.exportTab === "vtt" ? "true" : "false");
    exportTabJsonBtn.setAttribute("aria-pressed", state.exportTab === "json" ? "true" : "false");
    exportDialogSub.textContent = `${state.title} · ${state.durationSec.toFixed(2)}s @ 24 kHz · ${state.words.filter((w) => w.startSec != null).length} word timestamps`;
    exportPreviewPre.textContent = state.exportTab === "json" ? getCurrentJson() : getCurrentVtt();
  }

  function downloadWav() {
    if (!state.pcm.length) return;
    const wav = encodeWavPcm16(state.pcm, SAMPLE_RATE);
    const slug = (state.presetId || "read-along").replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
    triggerBlobDownload(wav, `${slug}-read-along.wav`, "audio/wav");
    setStatus(`Exported 24 kHz 16-bit PCM WAV (${(wav.byteLength / 1024).toFixed(0)} KB).`, "ok");
  }

  function downloadVtt() {
    const vtt = getCurrentVtt();
    const slug = (state.presetId || "read-along").replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
    triggerBlobDownload(vtt, `${slug}-karaoke.vtt`, "text/vtt;charset=utf-8");
    setStatus("Exported word-synced WebVTT karaoke captions (.vtt).", "ok");
  }

  function downloadJson() {
    const json = getCurrentJson();
    const slug = (state.presetId || "read-along").replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
    triggerBlobDownload(json, `${slug}-timestamps.json`, "application/json;charset=utf-8");
    setStatus("Exported word-timestamp manifest (.json).", "ok");
  }

  async function copyVttToClipboard() {
    const vtt = getCurrentVtt();
    try {
      await navigator.clipboard.writeText(vtt);
      setStatus("Copied word-synced WebVTT karaoke captions to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access unavailable — use Download .vtt instead.", "err");
    }
  }

  // ── Event Wiring ───────────────────────────────────────────────────────────

  synthesizeBtn.addEventListener("click", () => void runSynthesis());

  enginePhononBtn.addEventListener("click", () => {
    if (state.engine === "phonon") return;
    state.engine = "phonon";
    renderVoiceOptions();
    renderTelemetryAndControls();
    setStatus("Selected Phonon-31M Streaming TTS (Transformers.js 4.3.2, 35.0 MB WebGPU / 64.4 MB CPU WASM).");
  });

  engineKokoroBtn.addEventListener("click", () => {
    if (state.engine === "kokoro") return;
    state.engine = "kokoro";
    renderVoiceOptions();
    renderTelemetryAndControls();
    setStatus("Selected Kokoro-82M Timestamped (CPU WASM q8, 92.9 MB, native neural phoneme durations).");
  });

  voiceSelect.addEventListener("change", () => {
    state.voiceByEngine[state.engine] = voiceSelect.value;
    const v = getVoiceById(state.engine, voiceSelect.value);
    voiceDesc.textContent = v.description;
  });

  rulerToggleBtn.addEventListener("click", () => {
    state.readingRuler = !state.readingRuler;
    updateReadingRulerPosition(Math.max(0, state.activeWordIdx));
    renderTelemetryAndControls();
  });

  dyslexiaToggleBtn.addEventListener("click", () => {
    state.dyslexiaSpacing = !state.dyslexiaSpacing;
    readingSurface.dataset.dyslexia = state.dyslexiaSpacing ? "true" : "false";
    readingSurfaceWrap.dataset.dyslexia = state.dyslexiaSpacing ? "true" : "false";
    updateReadingRulerPosition(Math.max(0, state.activeWordIdx));
    renderTelemetryAndControls();
  });

  bionicToggleBtn.addEventListener("click", () => {
    state.bionicFocus = !state.bionicFocus;
    paintBionicHighlight();
    renderTelemetryAndControls();
  });

  // Click any word on the reading sheet to seek audio directly to that timestamp
  readingSurface.addEventListener("click", (e) => {
    const idx = findWordIndexAtPoint(e.clientX, e.clientY);
    if (idx >= 0) seekToWordIndex(idx, { autoPlay: state.hasAudio });
  });

  // Keyboard word/sentence stepping + Space play/pause directly on reading surface
  readingSurface.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      const next = clamp((state.activeWordIdx < 0 ? 0 : state.activeWordIdx) + 1, 0, Math.max(0, state.words.length - 1));
      seekToWordIndex(next, { autoPlay: false });
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      const prev = clamp((state.activeWordIdx < 0 ? 0 : state.activeWordIdx) - 1, 0, Math.max(0, state.words.length - 1));
      seekToWordIndex(prev, { autoPlay: false });
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      stepSentence(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      stepSentence(-1);
    } else if (e.key === "Home") {
      e.preventDefault();
      seekToWordIndex(0, { autoPlay: false });
    } else if (e.key === "End") {
      e.preventDefault();
      seekToWordIndex(Math.max(0, state.words.length - 1), { autoPlay: false });
    } else if (e.key === " " && state.hasAudio) {
      e.preventDefault();
      if (studioAudio.paused) {
        studioAudio.playbackRate = state.speed;
        studioAudio.play().catch(() => {});
      } else {
        studioAudio.pause();
      }
    }
  });

  // Audio transport controls
  playPauseBtn.addEventListener("click", () => {
    if (!state.hasAudio) return;
    if (studioAudio.paused) {
      if (studioAudio.ended) studioAudio.currentTime = 0;
      studioAudio.playbackRate = state.speed;
      studioAudio.play().catch((err) => {
        setStatus(`Playback blocked: ${String(err?.message || err)}`, "err");
      });
    } else {
      studioAudio.pause();
    }
  });

  stopBtn.addEventListener("click", () => {
    if (!state.hasAudio) return;
    studioAudio.pause();
    seekToTime(0, { autoPlay: false });
  });

  prevSentBtn.addEventListener("click", () => stepSentence(-1));
  nextSentBtn.addEventListener("click", () => stepSentence(1));

  speedRange.addEventListener("input", () => {
    state.speed = clamp(Number(speedRange.value) || DEFAULT_SPEED, MIN_SPEED, MAX_SPEED);
    studioAudio.playbackRate = state.speed;
    if ("preservesPitch" in studioAudio) studioAudio.preservesPitch = true;
    speedOut.textContent = `${state.speed.toFixed(2)}×`;
  });

  studioAudio.addEventListener("play", () => {
    state.playing = true;
    startPlaybackLoop();
    renderTelemetryAndControls();
  });
  studioAudio.addEventListener("pause", () => {
    state.playing = false;
    stopPlaybackLoop();
    syncFromAudioClock();
    renderTelemetryAndControls();
  });
  studioAudio.addEventListener("ended", () => {
    state.playing = false;
    stopPlaybackLoop();
    state.currentTimeSec = state.durationSec;
    paintKaraokeHighlights(Math.max(0, state.words.length - 1), true);
    renderTelemetryAndControls();
  });
  studioAudio.addEventListener("timeupdate", () => {
    if (!state.playing) syncFromAudioClock();
  });

  // Interactive waveform canvas click/drag & keyboard scrubbing
  function seekFromCanvasPointer(clientX) {
    if (!state.hasAudio || state.durationSec <= 0) return;
    const rc = waveformCanvas.getBoundingClientRect();
    if (!rc.width) return;
    const frac = clamp((clientX - rc.left) / rc.width, 0, 1);
    seekToTime(frac * state.durationSec, { autoPlay: false });
  }
  let scrubbingCanvas = false;
  waveformCanvas.addEventListener("pointerdown", (e) => {
    if (!state.hasAudio) return;
    scrubbingCanvas = true;
    waveformCanvas.setPointerCapture?.(e.pointerId);
    seekFromCanvasPointer(e.clientX);
  });
  waveformCanvas.addEventListener("pointermove", (e) => {
    if (scrubbingCanvas) seekFromCanvasPointer(e.clientX);
  });
  waveformCanvas.addEventListener("pointerup", () => {
    scrubbingCanvas = false;
  });
  waveformCanvas.addEventListener("keydown", (e) => {
    if (!state.hasAudio) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      seekToTime(state.currentTimeSec + 0.5, { autoPlay: false });
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekToTime(state.currentTimeSec - 0.5, { autoPlay: false });
    } else if (e.key === " ") {
      e.preventDefault();
      playPauseBtn.click();
    }
  });

  // Inline passage editor
  passageEditor.addEventListener("input", () => {
    const len = passageEditor.value.length;
    const wordsCount = (passageEditor.value.trim().match(/\S+/g) || []).length;
    editorCharMeta.textContent = `${len} chars · ${wordsCount} words`;
  });

  applyEditorBtn.addEventListener("click", () => {
    const edited = passageEditor.value.trim();
    if (!edited) {
      setStatus("Passage cannot be empty.", "err");
      return;
    }
    loadPassage({
      presetId: "custom",
      kicker: "EDITED PASSAGE · LOCAL",
      title: state.presetId === "custom" ? state.title : `${state.title} (Edited)`,
      text: edited,
    });
  });

  // Export dialog & quick export buttons
  inspectExportBtn.addEventListener("click", () => {
    renderExportDialogPreview();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  });
  exportTabVttBtn.addEventListener("click", () => {
    state.exportTab = "vtt";
    renderExportDialogPreview();
  });
  exportTabJsonBtn.addEventListener("click", () => {
    state.exportTab = "json";
    renderExportDialogPreview();
  });
  quickWavBtn.addEventListener("click", downloadWav);
  quickVttBtn.addEventListener("click", downloadVtt);
  quickJsonBtn.addEventListener("click", downloadJson);
  dialogWavBtn.addEventListener("click", downloadWav);
  dialogVttBtn.addEventListener("click", downloadVtt);
  dialogJsonBtn.addEventListener("click", downloadJson);
  dialogCopyVttBtn.addEventListener("click", () => void copyVttToClipboard());
  exportDialogCloseBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialogDoneBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialog.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });

  // File input, workspace drag-and-drop, and PWA launchQueue (DOCUMENT_FILE_HANDLERS)
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  docFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = docFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    docFileInput.value = "";
  });

  workspaceFrame.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      workspaceFrame.dataset.dropHover = "true";
    }
  });
  workspaceFrame.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  workspaceFrame.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    clearDropHover();
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedFile(file);
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched document: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // Keep Reading Ruler & waveform aligned on resize and color-scheme transitions
  const onResize = () => {
    updateReadingRulerPosition(Math.max(0, state.activeWordIdx));
    drawWaveformCanvas();
  };
  globalThis.addEventListener("resize", onResize);
  const darkMql = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMql?.addEventListener?.("change", drawWaveformCanvas);

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  phononLoader = createModelLoader({
    mount: $("loader-phonon"),
    group: false,
    label: "Engine 1 · Phonon-31M Streaming TTS",
    model: {
      modelId: "onnx-community/phonon-31m-en-ONNX",
      runtime: PHONON_RUNTIME,
      dtype: "q4f16 / int8",
      sizeMB: PHONON_WEBGPU_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => phononClient.load(onProgress),
    onReady: (info) => {
      state.ready.phonon = true;
      const devLabel = info?.device === "webgpu" ? "WebGPU" : "CPU WASM";
      const dtLabel = info?.dtype || "q4f16";
      state.diagnostics.phononBackend = `${devLabel} · ${dtLabel}`;
      if (state.engine === "phonon" && !state.hasAudio) {
        state.diagnostics.backend = devLabel;
        state.diagnostics.dtype = dtLabel;
      }
      renderTelemetryAndControls();
      if (!state.synthesizing && !state.hasAudio) {
        setStatus(
          `Phonon-31M ready (${devLabel} ${dtLabel}). Click Synthesize & Read Aloud to start karaoke playback.`,
          "ok",
        );
      }
    },
    onError: (err) => {
      state.ready.phonon = false;
      setStatus(`Phonon-31M load error: ${String(err?.message || err)}`, "err");
      renderTelemetryAndControls();
    },
    dispose: () => phononClient.dispose("Phonon-31M released from memory"),
    onDispose: () => {
      state.ready.phonon = false;
      state.diagnostics.phononBackend = "Released";
      renderTelemetryAndControls();
    },
  });

  kokoroLoader = createModelLoader({
    mount: $("loader-kokoro"),
    group: false,
    label: "Engine 2 · Kokoro-82M Timestamped",
    model: {
      modelId: "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped",
      runtime: KOKORO_TS_RUNTIME,
      dtype: KOKORO_TS_DTYPE,
      sizeMB: KOKORO_TS_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => kokoroClient.load(onProgress),
    onReady: (info) => {
      state.ready.kokoro = true;
      const outs = Array.isArray(info?.outputs) ? info.outputs.join("+") : "waveform+durations";
      state.diagnostics.kokoroBackend = `CPU WASM q8 · ${outs}`;
      if (state.engine === "kokoro" && !state.hasAudio) {
        state.diagnostics.backend = "CPU WASM";
        state.diagnostics.dtype = "q8";
      }
      renderTelemetryAndControls();
      if (!state.synthesizing && !state.hasAudio) {
        setStatus(
          "Kokoro-82M Timestamped ready (CPU WASM q8, native durations). Click Synthesize to generate word-aligned audio.",
          "ok",
        );
      }
    },
    onError: (err) => {
      state.ready.kokoro = false;
      setStatus(`Kokoro-82M Timestamped load error: ${String(err?.message || err)}`, "err");
      renderTelemetryAndControls();
    },
    dispose: () => kokoroClient.dispose("Kokoro-82M Timestamped released from memory"),
    onDispose: () => {
      state.ready.kokoro = false;
      state.diagnostics.kokoroBackend = "Released";
      renderTelemetryAndControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [phononLoader, kokoroLoader],
      title: `Read-Along Speech Engines (~${COMBINED_WEBGPU_PACK_MB} MB combined · 2 Models)`,
      description:
        "Download Phonon-31M (35.0 MB WebGPU q4f16 / 64.4 MB CPU WASM int8) for ultra-fast streaming voices or Kokoro-82M Timestamped (92.9 MB CPU WASM q8) for native neural phoneme durations — or cache both privately.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const webMcp = registerReadAlongWebMcpTools({
    getState: () => state,
    applyPassageAndOptions: ({ presetId, text, speed, readingRuler, dyslexiaSpacing } = {}) => {
      if (typeof text === "string" && text.trim()) {
        loadPassage({ presetId: "custom", title: "Agent Passage", kicker: "WEBMCP PASSAGE", text });
      } else if (typeof presetId === "string" && presetId.trim()) {
        const p = getPassagePreset(presetId);
        loadPassage({
          presetId: p.id,
          kicker: p.kicker,
          title: p.title,
          text: p.text,
          recommendedPhononVoice: p.recommendedPhononVoice,
          recommendedKokoroVoice: p.recommendedKokoroVoice,
        });
      }
      if (Number.isFinite(speed)) {
        state.speed = clamp(Number(speed), MIN_SPEED, MAX_SPEED);
        studioAudio.playbackRate = state.speed;
      }
      if (typeof readingRuler === "boolean") state.readingRuler = readingRuler;
      if (typeof dyslexiaSpacing === "boolean") state.dyslexiaSpacing = dyslexiaSpacing;
      renderReadingSurface();
      renderTelemetryAndControls();
      return { ok: true, title: state.title, wordCount: state.words.length, speed: state.speed };
    },
    exportVtt: getCurrentVtt,
  });

  globalThis.addEventListener("pagehide", () => {
    stopPlaybackLoop();
    clearCustomHighlights();
    revokeAudioUrl();
    webMcp.cleanup();
    shell.destroy?.();
    globalThis.removeEventListener("resize", onResize);
    phononClient.terminate();
    kokoroClient.terminate();
  });

  // Initial render
  renderPresetButtons();
  renderVoiceOptions();
  passageEditor.value = state.text;
  editorCharMeta.textContent = `${state.text.length} chars · ${state.words.length} words`;
  renderReadingSurface();
  renderWordLedger();
  renderTelemetryAndControls();

  return {
    state,
    runSynthesis,
    seekToWordIndex,
    seekToTime,
    loadPassage,
    getCurrentVtt,
    getCurrentJson,
    studioPack,
  };
}
